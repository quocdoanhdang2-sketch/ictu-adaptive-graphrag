---
name: ragas-benchmark
description: Quy trình đánh giá định lượng hệ thống ICTU Adaptive GraphRAG bằng RAGAS với OpenAI làm LLM-as-a-Judge độc lập, hỗ trợ Ablation Study và xuất kết quả CSV + bảng LaTeX.
---

# RAGAS Benchmark & Ablation Evaluation (`ragas-benchmark`)

## Mục tiêu
Đánh giá khách quan, tái lập được (reproducible) hiệu năng của hệ thống hỏi đáp quy chế ICTU trên tập câu hỏi chuẩn hóa (`data/eval_dataset/`), so sánh giữa các cấu hình Ablation và xuất sẵn bảng số liệu CSV + LaTeX cho báo cáo khoa học / khóa luận.

## Nguyên tắc cốt lõi

### 1. Độc lập mô hình chấm điểm (Cross-Family Judge)
- **Hệ thống được đánh giá (System Under Test - SUT)**: Dùng **Google Gemini** (`GEMINI_FAST_MODEL`, `GEMINI_STRONG_MODEL`, `EMBEDDING_MODEL`).
- **Bộ chấm điểm (RAGAS Judge)**: Bắt buộc dùng **OpenAI** (`OPENAI_JUDGE_MODEL`, mặc định `gpt-4o-mini` qua `langchain-openai`) làm LLM-as-a-Judge độc lập.
- Không dùng Gemini để tự chấm câu trả lời của Gemini nhằm loại bỏ thiên lệch tự ưu tiên (self-preference bias).

### 2. Bộ chỉ số đánh giá (Metrics)
- **RAGAS Core Metrics**:
  - `faithfulness`: Mức độ trung thực của câu trả lời so với ngữ cảnh truy xuất (chống hallucination).
  - `answer_relevancy`: Mức độ liên quan và đầy đủ của câu trả lời với câu hỏi.
  - `context_precision`: Độ chính xác xếp hạng của các điều khoản được truy xuất.
  - `context_recall`: Độ phủ của các điều khoản cần thiết so với ground truth.
- **System Telemetry Metrics** (trích từ `AgentState`):
  - `avg_latency_ms` & `p95_latency_ms`
  - `avg_total_tokens`
  - `avg_retries` & `abstention_rate` (tỉ lệ fallback trung thực trên câu hỏi ngoài phạm vi / thiếu căn cứ)

### 3. Cấu hình Ablation Study chuẩn
Chạy cùng một tập câu hỏi kiểm thử trên tối thiểu 4 cấu hình:
1. `B1_Vector_Only`: Chỉ Neo4j Vector Search + 1 lần sinh câu trả lời (không Graph, không Verifier).
2. `B2_Hybrid_NoGraph`: Neo4j Vector + BM25 (RRF) + 1 lần sinh (không Graph Traversal, không Verifier).
3. `B3_Adaptive_GraphRAG_NoVerifier`: Router + Hybrid + Graph Traversal (`THAM_CHIEU`, `CO_NGOAI_LE`, `SUA_DOI_BO_SUNG`), không vòng Verifier/Retry.
4. `Full_MultiAgent_GraphRAG`: Đầy đủ 4 node `router` → `retriever` → `hypothesis` → `verifier` (`max_retries=2`).

### 4. Chuẩn xuất kết quả (`results/`)
Mỗi lần chạy benchmark phải lưu tự động:
1. `results/eval_detailed_<config>_<timestamp>.csv`: Kết quả chi tiết từng câu hỏi (question, category, ground_truth, answer, contexts, các điểm RAGAS, latency_ms, token_usage, retry_count).
2. `results/ablation_summary.csv`: Bảng tổng hợp trung bình ± độ lệch chuẩn theo từng cấu hình.
3. `results/ablation_table.tex`: Bảng LaTeX hoàn chỉnh sử dụng `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), tự động in đậm (`\textbf{...}`) giá trị tốt nhất theo từng cột để chèn trực tiếp vào báo cáo.
4. Biểu đồ so sánh (`.png`, 300 DPI) bằng `matplotlib` lưu trong `results/`.
