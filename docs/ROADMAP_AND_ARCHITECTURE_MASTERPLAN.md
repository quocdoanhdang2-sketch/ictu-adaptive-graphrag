# KẾ HOẠCH TỔNG THỂ KIẾN TRÚC, NÂNG TẦM KHOA HỌC & LỘ TRÌNH THỰC CHIẾN
## Dự án: ICTU Adaptive GraphRAG (Multi-Agent GraphRAG + Hypothesis Verification)

> **Tài liệu tổng hợp chiến lược phát triển toàn diện** — bao phủ từ đánh giá hiện trạng, tách phân tầng Backend–Frontend, cấu trúc mã nguồn AI, hạ tầng phần cứng, nâng tầm công bố khoa học quốc tế, chuyển giao đa miền, đến quy trình kiểm chuẩn và review code từng bước.
>
> - **Kho lưu trữ GitHub:** [quocdoanhdang2-sketch/ictu-adaptive-graphrag](https://github.com/quocdoanhdang2-sketch/ictu-adaptive-graphrag) (`main` @ `24c7cc3`)
> - **Nhóm thực hiện:** Đặng Quốc Doanh & Ngô Quang Minh (Khoa học Máy tính K23A — ICTU)
> - **Cập nhật:** Tháng 12/2026

---

## 1. Đánh giá Hiện trạng & Tính Độc đáo của Dự án

### 1.1. Tại sao dự án KHÔNG bị "chung chung hóa"?
Khác với các chatbot RAG đại trà chỉ cắt nhỏ văn bản và gọi Vector Search phẳng, **ICTU Adaptive GraphRAG** sở hữu 4 lợi thế khác biệt rõ rệt:
1. **Dữ liệu & Ontology pháp quy 2 tầng đặc thù tiếng Việt:** 52 văn bản quy chế ICTU/ĐHTN/BGDĐT được chuẩn hóa Unicode NFC, nạp 3 pha lên Neo4j 5.26 với **4.351 nút** (`2.431 Khoan`, `977 SemanticEntity`) và **4.988 cạnh** (`186 THAM_CHIEU`, `40 CO_NGOAI_LE`, `3 SUA_DOI_BO_SUNG`), **0% thiếu embedding 768d**.
2. **Kiến trúc 4 Tác tử có kiểm chứng ký hiệu (Neuro-Symbolic Verification):** Kết hợp định tuyến thích ứng (`LinearSVC` cục bộ 90% hold-out trong `4,55 ms` + LLM fallback), 7 Runtime Skills (Hybrid RRF $k=60$, Graph 2-hop, Temporal Conflict Checker, Academic Calculator, SQLite Table Skill, Rerank, Exact Lookup), vòng tự sửa lỗi có chặn (`max_retries = 2`) và cơ chế **Honest Fallback**.
3. **Nền tảng kiểm chuẩn khoa học vững chắc:** Tập vàng 180 câu (`Cohen's Kappa = 0.9531`), 900/900 lượt Ablation Study 5 chế độ (`892/900` đã chấm RAGAS bằng Google Gemini + Wilcoxon $N=172$), **153 cặp DPO** chuẩn HuggingFace TRL, **4/4 Quality Gates PASS** (`79 passed`, `6/6` Agent Harness invariants, chặn `8/8` Cypher Injection).
4. **Sẵn sàng nền tảng v3.0:** Đã có khung API FastAPI, Chainlit UI, Semantic Cache, SIS Adapter, webhook Zalo/Telegram, OpenTelemetry telemetry và cơ chế đa miền `ACTIVE_DOMAIN`.

### 1.2. Các nút thắt kỹ thuật & khoa học cần giải quyết để lên tầm mới
| Hạng mục | Hiện trạng đo được | Nguyên nhân gốc | Mục tiêu nâng cấp |
| :--- | :--- | :--- | :--- |
| **Độ trễ `full_system`** | `24,78 s` / truy vấn (`12.531` tokens) | Chạy tuần tự 4 agent + Verifier retry nhiều bước | Giảm xuống **`< 6–8 s`** bằng Parallel Retrieval + Selective Verification + Local SLM |
| **Điểm RAGAS tự động của `full_system`** | `Faith = 0.457`, `Ctx.P = 0.240` (dù Grounding đạt `98.28%`) | Mở rộng 10 chunks 2-hop gây loãng Context Precision; câu trả lời dài nhiều khuyến nghị bị phạt khi so với Ground Truth ngắn | Bổ sung **Context Pruning / Compression** giữ Top-4 chunks cốt lõi + tách riêng phần *Kết luận ngắn* và *Phân tích mở rộng* |
| **Kiến trúc giao diện** | Python kiêm cả lõi AI và Chainlit UI | Tối ưu cho demo khóa luận, chưa tối ưu UX/SEO/scale đa người dùng | Tách rõ **`backend/` (FastAPI)** và **`frontend/` (React/Next.js + SSE Streaming)** |
| **Phụ thuộc API thương mại** | Chạm 429 RPD/RPM trên Free Tier | Chạy hoàn toàn trên Gemini API ngoài | Fine-tune **SLM cục bộ (Qwen2.5-7B / Vistral-7B)** bằng DPO + chạy qua **vLLM On-Premise** |

---

## 2. Kiến trúc Phân tầng Backend – Frontend Chuẩn Production

Thay vì viết lại từ đầu, ta tái cấu trúc gọn gàng trên nền `src/app/api.py` (FastAPI đã sẵn sàng) và bổ sung tầng `frontend/` độc lập:

```mermaid
flowchart LR
    subgraph FE["Frontend (React + Vite / Next.js + Tailwind)"]
        CHAT["Chat Workspace\n(SSE Streaming)"]
        TRACE["4-Agent Trace Panel\n(Router -> Retriever -> Hyp -> Verifier)"]
        GRAPH["Interactive Subgraph\n(Cytoscape / Mermaid)"]
        ADMIN["Admin & Cán bộ Portal\n(Escalations + Analytics)"]
    end

    subgraph GW["API Gateway / Reverse Proxy (Nginx / Caddy)"]
        AUTH["JWT / SSO ICTU + Rate Limit"]
    end

    subgraph BE["Backend (FastAPI - src/app/api.py)"]
        API["REST + SSE Endpoints\n/api/chat/stream, /api/advise, /api/analytics"]
        LG["LangGraph 4-Agent Engine"]
        CACHE["Redis Semantic Cache"]
    end

    subgraph DATA["Data & Inference Tier"]
        NEO["Neo4j 5.26 Cluster\n(KG + Vector + BM25)"]
        SQL["PostgreSQL / SQLite\n(Tables, Sessions, Escalations)"]
        LLM["vLLM On-Premise (SLM-DPO)\n+ Gemini Cloud Fallback"]
    end

    FE --> GW --> API
    API --> CACHE
    API --> LG
    LG --> NEO
    LG --> SQL
    LG --> LLM
```

### Cấu trúc thư mục mục tiêu
- `backend/` (hoặc giữ `src/` làm Python package lõi): FastAPI ASGI (`uvicorn` + `gunicorn` workers), thêm endpoint **SSE Streaming** (`POST /api/chat/stream`) đẩy từng sự kiện `router_done`, `retriever_done`, `hypothesis_done`, `verifier_done`, `token_chunk` về giao diện theo thời gian thực.
- `frontend/`: React + TypeScript + Vite (hoặc Next.js App Router) với 4 màn hình cốt lõi:
  1. **Cổng Hỏi đáp Sinh viên:** Chọn Hệ đào tạo / Khóa, chat đa lượt có streaming từng chữ, hiển thị thẻ trích dẫn nguyên văn và badge độ tin cậy.
  2. **Bảng Quan sát 4 Tác tử (Explainable AI Panel):** Thanh tiến trình trực quan từng tác tử, kỹ năng đã gọi, độ trễ từng node và đồ thị con truy xuất (`Khoan -> THAM_CHIEU / CO_NGOAI_LE`).
  3. **Trợ lý Cá nhân hóa Học vụ (SIS Advisor):** Nhập/đồng bộ bảng điểm để tính cảnh báo học vụ, dự báo học bổng và tiến độ tốt nghiệp.
  4. **Cổng Cán bộ Phòng Đào tạo:** Duyệt danh sách câu hỏi bị `Honest Fallback` (`escalations`), bổ sung câu trả lời chuẩn để tự động nạp vào Verified FAQ và xem dashboard `citation_drift_alert`.

---

## 3. Cấu trúc Mã nguồn AI Chuyên sâu & Nâng cấp Skills

### 3.1. Chuẩn hóa Cấu trúc Code AI (AI Engineering Best Practices)
1. **Prompt Registry có phiên bản (`configs/prompts/v1/*.yaml`):** Tách toàn bộ system prompt của 4 tác tử khỏi mã Python, quản lý phiên bản theo Git để A/B test và truy vết sai số khi thay đổi prompt.
2. **Structured Output bắt buộc (Pydantic v2 + JSON Schema):** Ép đầu ra của Router, Claim Extractor và Verifier tuân thủ schema nghiêm ngặt, loại bỏ lỗi parse regex.
3. **Tối ưu tốc độ suy luận (`24.8s → < 8s`):**
   - **Speculative Parallel Retrieval:** Chạy song song `hybrid_search_rrf`, `exact_clause_lookup` và `structured_table_skill` bằng `asyncio.gather` / `ThreadPoolExecutor`.
   - **Selective Verification:** Chỉ kích hoạt vòng kiểm chứng sâu + retry cho nhánh `GRAPH_TRAVERSAL` và `DEEP_HYPOTHESIS`; nhánh `HYBRID_SEARCH` đơn giản dùng bộ kiểm chứng trích dẫn xác định (0ms LLM).
   - **Context Compression (Top-4 Core Chunks):** Lọc nén các đoạn mở rộng 2-hop trước khi đưa vào Hypothesis Agent để vừa giảm 50% token vừa tăng mạnh `Context Precision`.

### 3.2. Các Runtime Skills Chiến lược cần Bổ sung (Ngoài 7 Skills Hiện có)
1. **`sis_credit_audit_skill` (Kiểm toán tín chỉ & điều kiện tốt nghiệp):** Đối chiếu tự động bảng điểm sinh viên với khung chương trình đào tạo từng ngành (tín chỉ bắt buộc, tự chọn, chuẩn đầu ra ngoại ngữ/tin học).
2. **`gpa_risk_monitor_skill` (Cảnh báo học vụ chủ động):** Mô phỏng kịch bản *"nếu kỳ này điểm trung bình dưới X thì có bị cảnh báo mức 1/2 hay buộc thôi học không?"* kèm đề xuất số tín chỉ cần học cải thiện.
3. **`regulation_diff_skill` (So sánh biến động quy chế theo thời gian):** Tự động lập bảng đối chiếu *Quy định cũ vs Quy định mới* dọc theo các cạnh `SUA_DOI_BO_SUNG` trên Neo4j.
4. **`cross_source_fact_checker_skill` (Kiểm chứng chéo đa nguồn):** Đối chiếu thứ bậc hiệu lực pháp lý 3 tầng (`BGDĐT → ĐHTN → ICTU`) để giải quyết mâu thuẫn quy định tự động.

---

## 4. Hạ tầng Phần cứng & Chiến lược Triển khai

Tùy theo quy mô sử dụng (phòng lab nghiên cứu hay triển khai chính thức cho 10.000+ sinh viên ICTU), lựa chọn 1 trong 3 cấu hình phần cứng sau:

| Cấp độ | Mục đích | GPU (LLM Inference) | CPU / RAM / Ổ cứng | Stack LLM đề xuất | Chi phí / Hiệu năng ước tính |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cấp 1: Lab / Nghiên cứu** | Phát triển, chấm RAGAS, fine-tune QLoRA DPO | **1× NVIDIA RTX 4090 / 3090 (24 GB VRAM)** | 8–16 cores, 32–64 GB RAM, 500 GB NVMe | `vLLM` / `Ollama` chạy `Qwen2.5-7B-Instruct (AWQ/INT4)` + `bge-m3` | ~25–40 tokens/s, phục vụ 5–10 người dùng đồng thời |
| **Cấp 2: Production Trường ĐH (Khuyên dùng)** | Triển khai chính thức cho toàn trường ICTU | **1× NVIDIA L40S / A100 (48–80 GB VRAM)** | 16–32 cores, 64–128 GB RAM, 1 TB NVMe RAID | `vLLM` chạy `Qwen2.5-14B / 32B (AWQ)` + `Neo4j 5.26` + `Redis` | Độ trễ **2–5 giây**, 50–100 yêu cầu/phút, 100% bảo mật dữ liệu nội bộ |
| **Cấp 3: Cloud Hybrid** | Không đầu tư GPU cứng ban đầu | Cloud GPU theo giờ (hoặc Gemini Pay-as-you-go) | VPS 4–8 vCPU, 16 GB RAM (chạy Neo4j + FastAPI + Frontend) | Neo4j + FastAPI trên VPS; LLM gọi API có Semantic Cache giảm 60% chi phí | Linh hoạt, chi phí thấp khi lưu lượng vừa phải |

### Vận hành Production (DevOps & LLMOps)
- **Đóng gói chuẩn hóa:** Multi-stage `Dockerfile` cho Backend & Frontend, triển khai qua `docker-compose.prod.yml` (hoặc Kubernetes Helm Chart nếu triển khai trên cụm server trường).
- **Quan sát hệ thống (Observability):** Thu thập OpenTelemetry spans (đã có nền trong `src/ops/telemetry_analytics.py`) đẩy về **Prometheus + Grafana** (theo dõi P50/P95 latency, tỷ lệ cache hit, tỷ lệ `Honest Fallback`, cảnh báo `citation_drift_alert`).
- **Sao lưu & Khôi phục:** Tự động chạy `neo4j-admin database dump` hàng tuần và kiểm định hồi quy trước khi nạp quyết định mới.

---

## 5. Chiến lược Huấn luyện Mô hình Ngôn ngữ Nhỏ (SLM) & Ổn định Dữ liệu DPO

Để xóa bỏ sự phụ thuộc vào quota API thương mại, hạ độ trễ xuống dưới 5 giây và tạo đóng góp khoa học sắc nét, nghiên cứu triển khai tuyến tinh chỉnh **QLoRA + DPO** trên tập cặp tự kiểm chứng `ictu_dpo_pairs.jsonl`.

### 5.1. So sánh & Lựa chọn Mô hình Nền (Base Models) cho Quy chế Tiếng Việt
| Mô hình nền | Tham số | Ngữ cảnh | Điểm mạnh nổi bật cho ICTU LegalQA | VRAM huấn luyện (Unsloth 4-bit) | Khuyến nghị |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **`Qwen2.5-7B-Instruct`** | 7.6B | 128K | Tiếng Việt rất mạnh, tuân thủ cấu trúc JSON/trích dẫn tốt, ổn định khi học DPO | ~9–11 GB (chạy tốt trên **Colab T4 15GB**) | **Ưu tiên #1 (Baseline chính)** |
| **`Llama-3.1-8B-Instruct`** | 8.0B | 128K | Năng lực suy luận logic đa bước & đa ngôn ngữ mạnh, hệ sinh thái Unsloth/vLLM tối ưu | ~10–12 GB (Colab T4 / L4) | **Ưu tiên #2 (Đối chứng khoa học)** |
| **`Gemma-2-9B-It`** | 9.2B | 8K | Văn phong tiếng Việt tự nhiên, bám sát ngữ cảnh nguồn tốt, ít bịa đặt | ~13–15 GB (Colab L4 24GB / Kaggle 2×T4) | **Ưu tiên #3 (So sánh độ trung thực)** |
| **`Vistral-7B-Chat` / `Mistral-7B-v0.3`** | 7.2B | 32K | Tối ưu từ vựng tiếng Việt (`Vistral`), nhẹ, tốc độ suy luận rất nhanh | ~9–10 GB (Colab T4 15GB) | Phù hợp chạy on-premise cấu hình thấp |
| **`Qwen2.5-14B-Instruct`** | 14.7B | 128K | Suy luận pháp lý & đa điều kiện tiệm cận mô hình đóng lớn | ~18–22 GB (Colab Pro A100 40GB / L40S) | **Bản Production Trường ĐH** |

### 5.2. Quy trình Làm sạch & Ổn định Tập Dữ liệu Huấn luyện DPO (`ictu_dpo_pairs.jsonl`)
Để tránh hiện tượng *loss dao động*, *reward hacking* hoặc *length bias* (mô hình chỉ học viết dài hơn thay vì viết đúng hơn) khi train DPO:
1. **Tiêu chuẩn lọc cặp `(prompt, chosen, rejected)` chất lượng cao:**
   - `chosen` bắt buộc có `verification_passed == True`, chứa ít nhất 1 trích dẫn chuẩn `[Số hiệu văn bản - Điều X, Khoản Y]` khớp 100% với ngữ cảnh truy xuất.
   - `rejected` phải là bản chưa qua kiểm chứng hoặc bản mắc lỗi thực tế (thiếu ngoại lệ, sai thẩm quyền, thiếu trích dẫn), **tuyệt đối loại bỏ** các dòng fallback 0-token hay lỗi mạng.
   - **Cân bằng độ dài (Anti-Length-Bias):** Lọc bỏ các cặp có tỷ lệ độ dài `len(chosen) / len(rejected) > 2.2` hoặc biên tập gọn phần `chosen` để mô hình học **chính xác về mặt pháp lý**, không học kéo dài câu.
2. **Mở rộng & Phân tầng tập dữ liệu:** Mở rộng từ **153 cặp hiện có** lên **500–1.000 cặp** chia tỷ lệ `85% train / 15% val` phân tầng theo đúng 5 nhóm câu hỏi (`simple_lookup`, `cross_reference`, `multi_condition_calc`, `exception_temporal`, `multi_turn_context`).
3. **Đánh giá ổn định sau mỗi checkpoint:** Lưu checkpoint sau mỗi 0.5 epoch, đo đồng thời `eval_loss`, `rewards/margins` (phải tăng đều dương) và chạy kiểm thử nhanh trên bộ 30 câu lõi ("Golden Canary Set") để chọn checkpoint tốt nhất trước khi xuất mô hình.

### 5.3. Hướng dẫn Huấn luyện Thực tế trên Google Colab / Kaggle / RunPod (Unsloth)
| Nền tảng | GPU khả dụng | Chi phí | Thời gian train 500 cặp DPO (7B) | Phù hợp |
| :--- | :--- | :--- | :---: | :--- |
| **Google Colab Free** | NVIDIA T4 (15 GB) | Miễn phí | ~25–35 phút | Thử nghiệm nhanh `Qwen2.5-7B` (batch=1, grad_accum=8) |
| **Kaggle Notebooks** | 2× T4 (30 GB) / P100 | Miễn phí (30h/tuần) | ~20–30 phút | Chạy ổn định không dễ bị ngắt phiên như Colab Free |
| **Google Colab Pro** | L4 (24 GB) / A100 (40 GB) | ~10 USD/tháng | ~8–12 phút | Train `Qwen2.5-7B/14B`, `Llama-3.1-8B`, `Gemma-2-9B` |
| **RunPod / Vast.ai** | RTX 4090 (24 GB) / A40 (48 GB) | ~0.35–0.55 USD/giờ | ~6–10 phút | Huấn luyện đa mô hình so sánh cho bài báo khoa học |

**Bộ siêu tham số DPO ổn định khuyến nghị với Unsloth + HuggingFace TRL (`scripts/train_dpo_trl.py`):**
- **Quantization & LoRA:** `load_in_4bit=True`, `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`, `use_gradient_checkpointing="unsloth"`.
- **DPO Trainer:** `beta=0.1`, `learning_rate=5e-6`, `lr_scheduler_type="cosine"`, `warmup_ratio=0.1`, `num_train_epochs=2`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_length=4096`, `max_prompt_length=3072`, `bf16=True` (trên L4/A100) hoặc `fp16=True` (trên T4).
- **Xuất mô hình & Cắm thẳng vào hệ thống hiện tại:** Sau khi train xong, gộp adapter LoRA và xuất định dạng `AWQ 4-bit` (cho `vLLM`) hoặc `GGUF Q4_K_M` (cho `Ollama`), sau đó chỉ cần đặt `LLM_PROVIDER=openai_compat` trong `.env` là toàn bộ 4 Agent chạy cục bộ 100% không tốn phí API.

---

## 6. Nâng tầm Khoa học & Lộ trình Công bố Quốc tế

Để đưa công trình từ khóa luận tốt nghiệp lên **bài báo khoa học chuẩn hội nghị quốc tế (ACL / EMNLP / NAACL Findings / SIGIR / RIVF / KSE / SOICT)**:

1. **Đóng gói & Công bố Benchmark mở `ICTU-MultiHop-LegalQA`:**
   - Mở rộng từ **180 câu lên 500–600 câu hỏi** phân tầng đầy đủ 5 nhóm, giữ độ đồng thuận liên người đánh giá **Cohen's $\kappa \ge 0.85$**.
   - Xuất bản công khai trên **HuggingFace Datasets** kèm Dataset Card, thẻ kiểm soát PII và kịch bản tái lập 1 lệnh (`reproduce_paper.sh`).
2. **Nâng cấp Khung Đánh giá Định lượng (Chống thiên lệch Judge):**
   - **Đánh giá đa trọng tài độc lập (Multi-Judge):** Kết hợp ít nhất 2 LLM-as-a-Judge khác họ mô hình (ví dụ `GPT-4o` + `Claude 3.5 Sonnet` / `Gemini Pro`) để tránh thiên lệch tự chấm (*self-preference bias*).
   - **Thẩm định con người (Human Evaluation Rubric):** Chấm mù trên mẫu đại diện 100 câu theo 4 tiêu chí pháp lý (Tính đúng pháp lý, Đủ điều kiện ngoại lệ, Chính xác trích dẫn, Tính trung thực khi thiếu căn cứ).
   - **Kiểm định thống kê chặt chẽ:** Báo cáo đầy đủ **Bootstrap 95% CI**, **Wilcoxon Signed-Rank Test** ($p$-value + effect size) và **Error Taxonomy** phân tích định lượng từng loại lỗi.
3. **Thí nghiệm Tự Cải thiện với DPO / RLVR:**
   - Mở rộng từ **153 cặp lên 500–1.000 cặp DPO** thu hoạch từ vòng Verifier tự sửa lỗi.
   - Chứng minh thực nghiệm: một mô hình nhỏ 7B tinh chỉnh bằng DPO trên tập cặp tự kiểm chứng có thể đạt chất lượng tiệm cận mô hình đóng lớn hơn với độ trễ giảm 3–4 lần.

---

## 7. Chiến lược Chuyển giao Đa miền (Domain-Agnostic Transfer)

Hệ thống đã có sẵn khung `configs/domains/` và `src/config/domain_loader.py`. Để nhân rộng sang **Luật Lao động, Quy định Y tế, hoặc Nội quy Doanh nghiệp**:
1. **Tách rời hoàn toàn Ontology theo tệp cấu hình:** Mỗi miền định nghĩa bộ nút/cạnh riêng (`configs/domains/<domain>.yaml`), quy tắc tách cấu trúc văn bản và bộ kỹ năng tính toán chuyên biệt (ví dụ: tính bảo hiểm xã hội, tính trợ cấp thôi việc cho Luật Lao động).
2. **Module Auto-Schema Mapping:** Xây dựng pipeline tự động đọc 5–10 văn bản mẫu của miền mới để đề xuất Ontology và mẫu regex tham chiếu chéo.
3. **Thí nghiệm Zero-Shot / Few-Shot Cross-Domain Transfer:** Đánh giá khả năng chuyển giao toàn bộ khung 4 tác tử sang bộ văn bản Luật Lao động Việt Nam để chứng minh tính tổng quát trong bài báo khoa học.

---

## 8. Quy trình Kiểm tra Dự án, Kiểm thử & Review Code

### 8.1. Hệ thống Kiểm định Tự động 5 Cổng (5 Quality Gates — CI/CD)
Mọi Pull Request hợp nhất vào `main` bắt buộc vượt qua 5 cổng tự động (`.github/workflows/ci.yml`):
1. **Gate 1 — Lint & Format:** `ruff check` + `ruff format --check` (0 lỗi chuẩn mã Python); `eslint` + `tsc --noEmit` cho `frontend/`.
2. **Gate 2 — Static Typing:** `mypy --strict src/` (0 lỗi kiểu dữ liệu tĩnh).
3. **Gate 3 — Security Audit:** `bandit -ll src/` + quét bí mật (`gitleaks` / GitHub Secret Scanning) đảm bảo tuyệt đối không lộ `.env` hay API key.
4. **Gate 4 — Unit, Adversarial & Agent Harness:** `pytest` (độ phủ mã nguồn `coverage >= 80%`) + `6/6` bất biến Agent Harness (chặn 100% Cypher Injection, giới hạn cứng `max_retries = 2`).
5. **Gate 5 — Semantic Regression Gate (khi cập nhật quy chế hoặc prompt):** Chạy kiểm thử hồi quy trên 30 câu lõi ("Golden Canary Set") — tự động từ chối hợp nhất nếu tỷ lệ Citation Grounding giảm `> 2%` hoặc độ trễ tăng `> 25%`.

### 8.2. Checklist Review Code Bắt buộc (Cho Nhóm Phát triển)
- [x] **An toàn Neo4j:** Mọi câu Cypher mới có đi qua `audit_read_only_cypher`, dùng tham số hóa `$param` và có `LIMIT <= 20` chưa?
- [x] **Chống lặp & Bảo vệ chi phí:** Mọi vòng gọi LLM mới có timeout, retry có trần và Circuit Breaker bảo vệ quota/checkpoint chưa?
- [x] **Bảo toàn ngữ cảnh:** Có cô lập `session_id`, `user_profile` và `chat_history` trong cache để tránh rò rỉ câu trả lời giữa các sinh viên khác hệ đào tạo không?
- [x] **Khả năng truy vết:** Có ghi đầy đủ `trace_logs`, `latency_by_node`, `prompt_version` và `total_tokens` cho mọi bước mới không?
- [x] **Kiểm thử kèm theo:** Mỗi tính năng mới hoặc lỗi vừa sửa có kèm tối thiểu 1 unit test tái hiện không?

---

## 9. Lộ trình Thực thi Từng bước (Step-by-Step Roadmap — 16 Tuần)

### Giai đoạn 1 (Tuần 1–3): Tối ưu Lõi AI & Khắc phục Điểm nghẽn RAGAS
- [x] Cài đặt **Context Compression (Top-4 Core Chunks)** và **Selective Verification 0ms-LLM** (`ground_claims(..., use_llm=False)` bỏ qua cả LLM grounding và LLM synthesis trên nhánh `HYBRID_SEARCH` không có xung đột, đã kiểm chứng 0 LLM calls bằng unit test).
- [x] Đo kiểm chứng **live latency & token probe** (`results/latency_probe_optimized.json`, 15 câu phân tầng trên Neo4j + Gemini live với `CONTEXT_COMPRESSION=true`, `SELECTIVE_VERIFICATION=true`): **`6/6` (100%) câu `HYBRID_SEARCH` kích hoạt `SELECTIVE_FAST_PASS` thật** (`2,98s – 8,93s` khi không dính 503), **tỷ lệ `< 8s` tăng từ `7,2% → 33,3%` (`5/15`)**, **trung vị giảm còn `13,46s`** (so với trung bình cũ `24,78s`), và **token trung bình giảm `-36,5%`** (`12.531 → 7.957` tokens, riêng `HYBRID_SEARCH` còn `~3.364` tokens). Trung bình chung `26,90s` do 2 câu `RETRY×2` (`ICTU_QA_004/013`) gặp bão `503/504` từ Gemini Free Tier — khẳng định mục tiêu `< 8s` ổn định trên mọi nhóm vẫn cần Local vLLM SLM (Giai đoạn 3).
- [x] Chẩn đoán và **chấm xong tròn `180/180` (`900/900` = 100%)** với Google Gemini Judge (`results/ablation_results.csv`, 4 biểu đồ 300 DPI, `README.md` đã đồng bộ): 3 câu `DIRECT` (`ICTU_QA_121/141/146`) tách chuẩn `not_applicable_direct`; 5 câu `judge_error` (`ICTU_QA_134/144/178/179/180`) đã chấm bù thành công (nâng `full_system` `Faithfulness` `0.457 → 0.4929`, `Ctx.P` `0.240 → 0.2671`, `Ctx.R` `0.583 → 0.6179`, `Ans.Corr` `0.365 → 0.3829`).
- [ ] Đối chiếu **Multi-Judge độc lập** (`--judge-provider both` với OpenAI + Gemini): mã nguồn đã sẵn sàng và pass unit test, nhưng **`OPENAI_API_KEY` hiện báo `429 - You have no credits remaining`** nên chưa chạy chấm live bằng OpenAI.
- [x] Tách toàn bộ `system_prompt` và `user_prompt_template` thực tế của 4 tác tử sang `configs/prompts/v1/agents.yaml` (`PROMPT_VERSION=v1`, ghi `prompt_version` vào `trace_logs`, có fallback an toàn về YAML cũ) và hợp nhất Pydantic v2 Structured Output về một nguồn duy nhất `src/agents/schemas.py`.

### Giai đoạn 2 (Tuần 4–7): Tách Phân tầng Frontend – Backend Chuẩn Production
- [x] Nâng cấp **live SSE Streaming** (`POST /api/chat/stream` phát `event: step` theo từng node LangGraph qua `workflow.stream(..., stream_mode="updates")`), bổ sung `GET /api/regulation-diff`, `POST /api/audit-credits` vào FastAPI ([src/app/api.py](file:///d:/Projects/ictu-adaptive-graphrag/src/app/api.py)), cài `redis==8.2.0` (`pyproject.toml` + `uv.lock`), dựng container `ictu-redis` (`redis:7-alpine`) trong `docker-compose.yml` và **kiểm thử E2E sống thành công** (`GET /health`: `neo4j=connected, semantic_cache_backend=redis, prompt_version=v1`; `GET /api/regulation-diff`: `200, count=3`; `POST /api/audit-credits` & `/api/advise`: `200`; `POST /api/chat/stream`: phát đúng `4` sự kiện `event: step` + `1` sự kiện `event: final`).
- [x] Hoàn thiện và build thành công `frontend/` (React + TypeScript + Vite — `tsc --noEmit && vite build` PASS) với đủ 4 màn hình: (1) Chat sinh viên có SSE Streaming, (2) Explainable 4-Agent Latency Timeline + Interactive SVG Subgraph Viewer, (3) SIS Credit Audit + Personalized Academic Advisor (`/api/advise`) + Regulation Diff Table (`/api/regulation-diff`), và (4) Admin Analytics KPIs + Escalation Portal có form duyệt trực tiếp (`/api/escalations/{id}/resolve`).
- [x] Bổ sung 2 kỹ năng mới: `sis_credit_audit_skill` (kèm dẫn chiếu `QĐ 580/QĐ-ĐHCNTT&TT`, `QĐ 1117/QĐ-ĐHCNTT&TT` và định mức tín chỉ cấu hình được) và `regulation_diff_skill`, đã nối vào `src/agents/retrieval_agent.py` & FastAPI; vượt qua toàn bộ 4 Quality Gates (`ruff`, `mypy` 62 files, `bandit -ll`, `92/92 pytest`, `6/6` Agent Harness invariants).

### Giai đoạn 3 (Tuần 8–12): Fine-Tuning SLM (DPO) & Triển khai Hạ tầng Thực tế
- [ ] Mở rộng tập dữ liệu DPO từ 153 lên **500+ cặp**, huấn luyện `Qwen2.5-7B-Instruct` bằng QLoRA + DPO trên GPU 24GB (`scripts/train_dpo_trl.py`).
- [ ] Triển khai thử nghiệm **On-Premise vLLM + Neo4j 5.26 + FastAPI + Frontend** qua Docker Compose kèm dashboard Grafana/Prometheus.
- [ ] Tích hợp thử nghiệm thực tế kênh **Zalo OA / Telegram Bot** cho nhóm sinh viên thử nghiệm beta tại ICTU và thu thập phản hồi thực.

### Giai đoạn 4 (Tuần 13–16): Công bố Khoa học & Chuyển giao Đa miền
- [ ] Mở rộng bộ Benchmark `ICTU-MultiHop-LegalQA` lên **500 câu**, thực hiện chấm mù bởi người đánh giá (Human Evaluation) và công bố lên HuggingFace.
- [ ] Chạy thí nghiệm chuyển giao đa miền trên bộ dữ liệu **Luật Lao động Việt Nam** (`ACTIVE_DOMAIN=labor_law_template`).
- [ ] Hoàn thiện bản thảo bài báo tiếng Anh (LaTeX chuẩn ACL/IEEE), rà soát toàn bộ 5 Quality Gates và nộp hội nghị quốc tế (RIVF / KSE / SOICT / ACL Findings).
