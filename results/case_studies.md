# Phân Tích Tình Huống Tiêu Biểu (Qualitative Case Studies)

Tài liệu được trích xuất tự động từ `results/checkpoints/` nhằm minh họa định tính ưu thế của **Full Multi-Agent Adaptive GraphRAG** so với `Naive RAG` và `Adaptive GraphRAG (No Verifier)`.

---

## Case Study 1: Tự kiểm chứng & Sửa sai (Self-Correction via Retry Loop)

- **Mã câu hỏi:** `ICTU_QA_041` | **Nhóm:** `simple_lookup`
- **Câu hỏi:** Thông tư số 08/2016/TT-BGDĐT quy định về chế độ giảm định mức giờ dạy áp dụng cho đối tượng nào?
- **Ground Truth:** Thông tư này áp dụng cho cán bộ công đoàn không chuyên trách trong các cơ sở giáo dục công lập thuộc hệ thống giáo dục quốc dân, bao gồm: trường mầm non, trường tiểu học, trường trung học cơ sở, trường trung học phổ thông, trường phổ thông có nhiều cấp học, trường chuyên biệt, trung tâm giáo dục nghề nghiệp-giáo dục thường xuyên, trung tâm giáo dục thường xuyên cấp tỉnh, trường trung cấp, trường cao đẳng, học viện, trường đại học và đại học.
- **Chiến lược Router:** `HYBRID_SEARCH` | **Retry:** `1/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.219 | 25.20 |
| Adaptive GraphRAG (No Verifier) | 0.250 | 0.403 | 27.86 |
| **Full System (Ours)** | 0.750 | 0.678 | 222.39 |

### So sánh câu trả lời
- **Naive RAG:** Thông tư số 08/2016/TT-BGDĐT áp dụng đối với giáo viên, giảng viên làm chủ tịch, phó chủ tịch công đoàn cơ sở, ủy viên ban chấp hành, tổ trưởng, tổ phó tổ công đoàn không chuyên trách trong các cơ sở giáo dục công lập thuộc hệ thống giáo dục quốc dân. [08/2016/TT-BGDĐT - Điều 1, Khoản 2]
- **No Verifier:** Thông tư số 08/2016/TT-BGDĐT áp dụng chế độ giảm định mức giờ dạy đối với giáo viên, giảng viên làm công tác công đoàn không chuyên trách (gồm chủ tịch, phó chủ tịch công đoàn cơ sở, ủy viên ban chấp hành, tổ trưởng, tổ phó tổ công đoàn không chuyên trách) trong các cơ sở giáo dục công lập thuộc hệ thống giáo dục quốc dân. Tuy nhiên, Thông tư này không áp dụng cho các đối tượng trên làm việc trong các trường trung cấp nghề, cao đẳng nghề. [08/2016/TT-BGDĐT - Điều 1, Khoản 1, Khoản 2, Khoản 3]
- **Full System (Ours):** - **Kết luận:** Thông tư số 08/2016/TT-BGDĐT quy định về chế độ giảm định mức giờ dạy áp dụng đối với giáo viên, giảng viên làm chủ tịch, phó chủ tịch công đoàn cơ sở, ủy viên ban chấp hành, tổ trưởng, tổ phó tổ công đoàn không chuyên trách trong các cơ sở giáo dục công lập thuộc hệ thống giáo dục quốc dân, bao gồm cả các trường đại học và học viện.
- **Căn cứ trích dẫn:** [Thông tư số 08/2016/TT-BGDĐT - Điều 1, Khoản 1 và Khoản 2]

---

## Case Study 2: Hội thoại Đa lượt & Hồ sơ Người dùng (Multi-turn Context)

- **Mã câu hỏi:** `ICTU_QA_110` | **Nhóm:** `multi_turn_context`
- **Câu hỏi:** Vậy với tình trạng học lực bình thường như em, em cần đăng ký tối thiểu bao nhiêu tín chỉ trong học kỳ tới?
- **Ground Truth:** Với sinh viên có học lực bình thường, khối lượng học tập tối thiểu cần đăng ký là 14 tín chỉ cho mỗi học kỳ, trừ học kỳ cuối khóa học.
- **Chiến lược Router:** `GRAPH_TRAVERSAL` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.429 | 0.563 | 10.30 |
| Adaptive GraphRAG (No Verifier) | 0.500 | 0.598 | 20.78 |
| **Full System (Ours)** | 1.000 | 0.820 | 33.33 |

### So sánh câu trả lời
- **Naive RAG:** **Kết luận trực tiếp:** Với tình trạng học lực bình thường, sinh viên cần đăng ký tối thiểu 14 tín chỉ trong mỗi học kỳ chính (trừ học kỳ cuối khóa học). Khối lượng này không áp dụng mức tối thiểu đối với học kỳ phụ.

**Căn cứ quy chế:** [1117/QĐ-ĐHCNTT&TT - Điều 9, Khoản 2]; [Quyết định Về việc ban hành Quy chế đào tạo đại học và cao đẳng hệ chính quy theo hệ thống tín chỉ - Điều 10, Khoản 3]; [Quyết định 43 - Điều 10, Khoản 3]; [580/QĐ-ĐHCNTT&TT - Điều 10, Khoản 3]
- **No Verifier:** Sinh viên hệ đào tạo cơ chế đặc thù có học lực bình thường cần đăng ký tối thiểu 14 tín chỉ cho mỗi học kỳ. Quy định này không áp dụng đối với học kỳ cuối khóa học và học kỳ phụ. [1117/QĐ-ĐHCNTT&TT - Điều 9, Khoản 2]
- **Full System (Ours):** **Kết luận:**
Sinh viên hệ cơ chế đặc thù có học lực bình thường phải đăng ký tối thiểu 14 tín chỉ trong mỗi học kỳ, trừ trường hợp học kỳ cuối khóa học.

**Căn cứ trích dẫn:**
[1117/QĐ-ĐHCNTT&TT - Điều 9, Khoản 2, Điểm a]

---

## Case Study 3: Ngoại lệ & Hiệu lực Văn bản (Temporal / Exception Graph Traversal)

- **Mã câu hỏi:** `ICTU_QA_139` | **Nhóm:** `exception_temporal`
- **Câu hỏi:** Theo Điều 2 Quy định ban hành kèm theo Quyết định số 488/QĐ-ĐHCNTT&TT, những nhóm đối tượng sinh viên nào bị loại trừ, không áp dụng quy định xét cấp học bổng này?
- **Ground Truth:** Theo Điều 2 Quy định kèm Quyết định số 488/QĐ-ĐHCNTT&TT, quy định chỉ áp dụng cho sinh viên đại học hệ chính quy trong thời gian đào tạo chuẩn; các đối tượng học đại học từ xa, đại học vừa làm vừa học và đại học chính quy hệ liên thông không thuộc diện áp dụng.
- **Chiến lược Router:** `GRAPH_TRAVERSAL` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.790 | 9.67 |
| Adaptive GraphRAG (No Verifier) | 1.000 | 0.790 | 47.78 |
| **Full System (Ours)** | 1.000 | 0.979 | 17.98 |

### So sánh câu trả lời
- **Naive RAG:** Kết luận trực tiếp: Theo quy định, các nhóm đối tượng sinh viên không được áp dụng quy định xét cấp học bổng này bao gồm sinh viên học hình thức đào tạo đại học từ xa, đại học vừa làm vừa học, và đại học chính quy hệ liên thông.

Căn cứ quy chế: [488/QĐ-ĐHCNTT&TT - Điều 2]
- **No Verifier:** **Kết luận trực tiếp:** Theo Điều 2 Quy định ban hành kèm theo Quyết định số 488/QĐ-ĐHCNTT&TT, các nhóm đối tượng sinh viên không áp dụng quy định xét cấp học bổng bao gồm sinh viên học hình thức đào tạo đại học từ xa, sinh viên học đại học vừa làm vừa học, và sinh viên đại học chính quy hệ liên thông.

**Căn cứ quy chế:** [488/QĐ-ĐHCNTT&TT - Điều 2]
- **Full System (Ours):** **Kết luận:**
Các nhóm đối tượng sinh viên không thuộc phạm vi áp dụng quy định xét cấp học bổng theo Quyết định số 488/QĐ-ĐHCNTT&TT bao gồm: sinh viên học hình thức đào tạo đại học từ xa, đại học vừa làm vừa học và đại học chính quy hệ liên thông. Quy định này chỉ áp dụng cho sinh viên đang theo học đại học hệ chính quy trong thời gian đào tạo chuẩn.

**Căn cứ trích dẫn:**
[Quyết định số 488/QĐ-ĐHCNTT&TT - Điều 2]
