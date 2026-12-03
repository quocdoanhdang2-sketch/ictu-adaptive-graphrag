# Danh Sách Câu Bất Đồng Giữa 2 Người Chấm (Inter-Annotator Disagreements)

- **Tổng số câu đối chiếu:** `180`
- **Số câu đồng thuận đưa vào Gold:** `175`
- **Số câu bất đồng cần thảo luận:** `5`
- **Cohen's Kappa (Strategy):** `0.9531` (*Almost perfect agreement*)
- **Cohen's Kappa (Ground Truth Approval):** `1.0000` (*Almost perfect agreement*)

| ID | Nhóm | Strategy (Doanh) | Strategy (Minh) | Duyệt (Doanh) | Duyệt (Minh) | Ghi chú |
|---|---|---|---|---|---|---|
| `ICTU_QA_004` | `exception_temporal` | `GRAPH_TRAVERSAL` | `HYBRID_SEARCH` | OK | OK | Đúng nhóm exception_temporal theo bộ luật 4 dòng / Gợi ý rà soát: hỏi hiệu lực/thi hành 1 Điều đơn lẻ, cân nhắc HYBRID_SEARCH hay GRAPH_TRAVERSAL |
| `ICTU_QA_009` | `exception_temporal` | `GRAPH_TRAVERSAL` | `HYBRID_SEARCH` | OK | OK | Đúng nhóm exception_temporal theo bộ luật 4 dòng / Gợi ý rà soát: hỏi hiệu lực/thi hành 1 Điều đơn lẻ, cân nhắc HYBRID_SEARCH hay GRAPH_TRAVERSAL |
| `ICTU_QA_099` | `exception_temporal` | `GRAPH_TRAVERSAL` | `HYBRID_SEARCH` | OK | OK | Đúng nhóm exception_temporal theo bộ luật 4 dòng / Gợi ý rà soát: hỏi hiệu lực/thi hành 1 Điều đơn lẻ, cân nhắc HYBRID_SEARCH hay GRAPH_TRAVERSAL |
| `ICTU_QA_104` | `exception_temporal` | `GRAPH_TRAVERSAL` | `HYBRID_SEARCH` | OK | OK | Đúng nhóm exception_temporal theo bộ luật 4 dòng / Gợi ý rà soát: hỏi hiệu lực/thi hành 1 Điều đơn lẻ, cân nhắc HYBRID_SEARCH hay GRAPH_TRAVERSAL |
| `ICTU_QA_134` | `exception_temporal` | `GRAPH_TRAVERSAL` | `HYBRID_SEARCH` | OK | OK | Đúng nhóm exception_temporal theo bộ luật 4 dòng / Gợi ý rà soát: hỏi hiệu lực/thi hành 1 Điều đơn lẻ, cân nhắc HYBRID_SEARCH hay GRAPH_TRAVERSAL |

## Kết quả Hòa giải (Adjudication Resolution)

- **`ICTU_QA_134`:** Chốt **`GRAPH_TRAVERSAL`** (câu hỏi đối chiếu QĐ 488/QĐ-ĐHCNTT&TT thay thế 03 quyết định học bổng cũ gồm QĐ 51, QĐ 365 và QĐ 499).
- **`ICTU_QA_004`, `ICTU_QA_009`, `ICTU_QA_099`, `ICTU_QA_104`:** Chốt giữ **`GRAPH_TRAVERSAL`** để đảm bảo tính nhất quán cho toàn nhóm `exception_temporal` (kiểm tra phạm vi hiệu lực, trách nhiệm thi hành và miễn giảm theo văn bản).
- **Tổng số câu đưa vào Gold chính thức (`data/eval_dataset/ictu_qa_gold.jsonl`):** **`180 / 180`** (175 câu đồng thuận trực tiếp + 5 câu hòa giải).
