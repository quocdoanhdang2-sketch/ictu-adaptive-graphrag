---
name: langgraph-debugger
description: Thiết kế, kiểm lỗi và giám sát LangGraph StateGraph 4 node (router, retriever, hypothesis, verifier): chống lặp vô hạn (max_retries=2), fallback trung thực khi thiếu chứng cứ, và ghi trace_logs đầy đủ.
---

# LangGraph Debugger & State Auditor (`langgraph-debugger`)

## Mục tiêu
Đảm bảo kiến trúc Multi-Agent `StateGraph` 4 node (`router` → `retriever` → `hypothesis` → `verifier`) vận hành ổn định, có thể truy vết đầy đủ cho Ablation Study và không bao giờ rơi vào vòng lặp vô hạn hoặc bịa đặt thông tin.

## Quy tắc bắt buộc

### 1. Kiểm soát vòng lặp Retry (Anti-Infinite-Loop)
- `AgentState` bắt buộc có hai trường:
  - `retry_count: int = 0`
  - `max_retries: int = 2` (trần cứng theo `.agent/rules/architecture.md`)
- Hàm điều kiện `should_retry(state: AgentState) -> Literal["retry", "end"]`:
  - Trả về `"end"` ngay lập tức nếu `state["verification_status"] == "PASS"`.
  - Trả về `"end"` nếu `state["retry_count"] >= state["max_retries"]`.
  - Chỉ trả về `"retry"` khi `verification_status in {"INSUFFICIENT_EVIDENCE", "CONTRADICTION", "MISSING_EXCEPTION"}` **và** `retry_count < max_retries`.
- Node `verifier` (hoặc edge chuyển tiếp) phải tăng `retry_count += 1` kèm `refinement_query` cụ thể (ví dụ: bổ sung từ khóa điều khoản còn thiếu, yêu cầu mở rộng cạnh `CO_NGOAI_LE` hoặc `SUA_DOI_BO_SUNG`) trước khi quay lại `retriever`.
- Khuyến nghị đặt `recursion_limit=15` khi gọi `graph.invoke(..., config={"recursion_limit": 15})` như lớp bảo vệ thứ hai.

### 2. Chính sách Fallback trung thực (Honest Abstention)
- Nếu sau khi chạm trần `retry_count >= max_retries` mà:
  - Tập bằng chứng `retrieved_contexts` rỗng, hoặc
  - `verifier` vẫn đánh giá `INSUFFICIENT_EVIDENCE` / `UNSUPPORTED`,
- Hệ thống **KHÔNG ĐƯỢC** xuất câu trả lời suy đoán. Phải chuyển sang thông điệp fallback chuẩn:
  > *"Hiện tại hệ thống chưa tìm thấy đủ căn cứ trực tiếp trong bộ văn bản quy chế ICTU được nạp để kết luận chính xác câu hỏi này. Bạn vui lòng tham khảo thêm tại Phòng Đào tạo / Phòng Công tác HSSV ICTU hoặc cung cấp thêm số hiệu văn bản liên quan."*
- Đồng thời vẫn đính kèm các điều khoản gần nhất (nếu có) dưới mục *"Tài liệu liên quan gần nhất đã tra cứu"* để người dùng tự kiểm tra.

### 3. Chuẩn ghi `trace_logs`, `latency_ms` và `token_usage`
Mỗi node (`router`, `retriever`, `hypothesis`, `verifier`) bắt buộc bọc logic trong timer (`time.perf_counter()`) và cập nhật vào `AgentState`:
- `latency_ms`: dict cộng dồn theo tên node (ví dụ `{"router": 210.5, "retriever": 145.2, "hypothesis": 980.0, "verifier": 640.3}`).
- `token_usage`: dict ghi `prompt_tokens`, `completion_tokens`, `total_tokens` theo từng node và tổng cộng.
- `trace_logs`: list các dict sự kiện theo thứ tự thời gian:
  ```python
  {
      "step": "verifier",
      "retry_count": 1,
      "decision": "RETRY",
      "reason": "Thiếu kiểm tra ngoại lệ tại Khoản 3 Điều 12",
      "latency_ms": 640.3,
      "tokens": {"prompt": 1200, "completion": 180},
  }
  ```

### 4. Checklist gỡ lỗi nhanh
1. **Loop không dừng**: Kiểm tra xem `retry_count` có bị ghi đè về `0` khi quay lại `retriever` hay không.
2. **State mất dữ liệu giữa các lượt retry**: Dùng `Annotated[list[...], operator.add]` cho `trace_logs` và cơ chế gộp (deduplicate by `node_id`) cho `retrieved_contexts`.
3. **LLM trả về JSON lỗi**: Dùng Pydantic `with_structured_output(...)` kèm try/except fallback an toàn.
