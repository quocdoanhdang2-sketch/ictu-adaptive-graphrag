# Phân Tích Tình Huống Tiêu Biểu (Qualitative Case Studies)

Tài liệu được trích xuất tự động từ `results/checkpoints/` nhằm minh họa định tính ưu thế của **Full Multi-Agent Adaptive GraphRAG** so với `Naive RAG` và `Adaptive GraphRAG (No Verifier)`.

---

## Case Study 1: Tự kiểm chứng & Sửa sai (Self-Correction via Retry Loop)

- **Mã câu hỏi:** `ICTU_QA_038` | **Nhóm:** `multi_condition_calc`
- **Câu hỏi:** Em là sinh viên năm nhất, đã hoàn thành học kỳ 1 với điểm trung bình chung là 2.5. Em muốn đăng ký học thêm ngành thứ hai không thuộc cơ chế đặc thù và khác ngành chính của em. Em có đủ điều kiện để đăng ký học cùng lúc hai chương trình không?
- **Ground Truth:** Bạn đủ điều kiện để đăng ký học cùng lúc hai chương trình vì đã kết thúc học kỳ thứ nhất, không thuộc diện xếp hạng học lực yếu (điểm trung bình chung 2.5 > 2.0) và ngành thứ hai thỏa mãn điều kiện khác ngành chính, không áp dụng cơ chế đặc thù.
- **Chiến lược Router:** `DEEP_HYPOTHESIS` | **Retry:** `1/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.631 | 6.82 |
| Adaptive GraphRAG (No Verifier) | 0.167 | 0.452 | 8.91 |
| **Full System (Ours)** | 0.700 | 0.728 | 35.03 |

### So sánh câu trả lời
- **Naive RAG:** Dựa trên các quy chế đào tạo của trường, để đăng ký học cùng lúc hai chương trình, sinh viên năm nhất cần đáp ứng các điều kiện cơ bản sau: (1) Ngành đào tạo chính ở chương trình thứ hai phải khác ngành đào tạo chính ở chương trình thứ nhất [Quyết định Về việc ban hành Quy chế đào tạo đại học và cao đẳng hệ chính quy theo hệ thống tín chỉ - Điều 17, Khoản 2]; (2) Đã kết thúc học kỳ thứ nhất năm học đầu tiên của chương trình thứ nhất [Quyết định Về việc ban hành Quy chế đào tạo đại học và cao đẳn
- **No Verifier:** Dựa trên các quy định hiện hành tại ICTU, việc sinh viên năm nhất hoàn thành học kỳ 1 với điểm trung bình chung tích lũy 2.5 muốn đăng ký học cùng lúc hai chương trình (không thuộc cơ chế đặc thù) cần thỏa mãn các điều kiện cụ thể. Theo Quyết định 1117/QĐ-ĐHCNTT&TT, sinh viên được phép đăng ký sau khi kết thúc học kỳ thứ nhất năm học đầu tiên và không thuộc diện xếp hạng học lực yếu. Tuy nhiên, các quy định khác như Quyết định 580/QĐ-ĐHCNTT&TT yêu cầu sinh viên phải được xếp trình độ năm thứ hai
- **Full System (Ours):** Dựa trên quy chế hiện hành của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), yêu cầu của bạn đã được kiểm chứng chính xác như sau:

Sinh viên năm nhất đã hoàn thành học kỳ 1 với điểm trung bình chung học tập là 2.5 **hoàn toàn có đủ điều kiện** để đăng ký học cùng lúc hai chương trình (học thêm ngành thứ hai khác ngành chính và không thuộc cơ chế đặc thù). 

Cụ thể, các điều kiện bao gồm:
1. **Về ngành đào tạo:** Ngành đào tạo chính ở chương trình thứ hai phải khác ngành đào tạo chính ở chương trình thứ nhất và chương trình thứ hai không phải là chương trình đào tạo áp dụng cơ chế đặc thù `[1117/QĐ-ĐHCNTT&TT - Điều 16, Khoản 2, điểm a]`.
2. **Về thời điểm và học lực:** Sinh viên

---

## Case Study 2: Hội thoại Đa lượt & Hồ sơ Người dùng (Multi-turn Context)

- **Mã câu hỏi:** `ICTU_QA_100` | **Nhóm:** `multi_turn_context`
- **Câu hỏi:** Vậy với hệ của em thì quy định này có áp dụng không?
- **Ground Truth:** Có, quy định này áp dụng đối với sinh viên các khóa đào tạo đại học hệ chính quy theo hệ thống học chế tín chỉ áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông.
- **Chiến lược Router:** `HYBRID_SEARCH` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.216 | 22.43 |
| Adaptive GraphRAG (No Verifier) | 0.667 | 0.600 | 9.03 |
| **Full System (Ours)** | 0.667 | 0.725 | 16.08 |

### So sánh câu trả lời
- **Naive RAG:** Việc quy định có áp dụng cho hệ đào tạo của sinh viên hay không phụ thuộc hoàn toàn vào lĩnh vực cụ thể của văn bản quy chế và hệ đào tạo mà sinh viên đang theo học. Đối với hoạt động ngoại khóa, quy định áp dụng cho sinh viên đại học hệ chính quy học tập trung tại Trường [113/QĐ-ĐHCNTT&TT - Điều 1, Khoản 2]. Đối với chính sách học bổng, quy định áp dụng cho sinh viên đại học hệ chính quy trong thời gian đào tạo chuẩn, đồng thời loại trừ sinh viên học hình thức vừa làm vừa học, từ xa và liên thô
- **No Verifier:** Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông (ban hành kèm theo Quyết định số 1117/QĐ-ĐHCNTT&TT) áp dụng cho sinh viên các khóa đào tạo đại học hệ chính quy theo hệ thống học chế tín chỉ áp dụng cơ chế đặc thù tại Trường. Do đó, sinh viên khóa K20 thuộc hệ cơ chế đặc thù này nằm trong phạm vi đối tượng áp dụng của quy định nêu trên.
- **Full System (Ours):** Quy chế đào tạo theo cơ chế đặc thù **có áp dụng** đối với sinh viên hệ cơ chế đặc thù (bao gồm sinh viên khóa K20) tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU). 

Theo quy định, quy chế này áp dụng đối với sinh viên các khóa đào tạo đại học hệ chính quy theo hệ thống học chế tín chỉ áp dụng cơ chế đặc thù tại Trường [Quyết định số 1117/QĐ-ĐHCNTT&TT - Điều 1, Khoản 2].

---

## Case Study 3: Ngoại lệ & Hiệu lực Văn bản (Temporal / Exception Graph Traversal)

- **Mã câu hỏi:** `ICTU_QA_179` | **Nhóm:** `exception_temporal`
- **Câu hỏi:** Quyết định số 1175/QĐ-ĐHCNTT&TT ngày 30/10/2017 về công tác thực tập tốt nghiệp thay thế cho quyết định cũ nào của Trường ĐH CNTT&TT?
- **Ground Truth:** Theo Điều 2 Quyết định số 1175/QĐ-ĐHCNTT&TT ngày 30/10/2017, Quyết định này có hiệu lực kể từ ngày ký và thay thế cho Quyết định số 739/QĐ-ĐHCNTT&TT ngày 27/9/2016 của Hiệu trưởng Trường Đại học Công nghệ Thông tin và Truyền thông.
- **Chiến lược Router:** `HYBRID_SEARCH` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.221 | 2.13 |
| Adaptive GraphRAG (No Verifier) | 1.000 | 0.221 | 8.75 |
| **Full System (Ours)** | 0.000 | 0.000 | 6.31 |

### So sánh câu trả lời
- **Naive RAG:** Dựa trên các văn bản quy chế và quyết định của Trường Đại học Công nghệ Thông tin và Truyền thông, hiện tại không có dữ liệu văn bản nào trong hệ thống đề cập đến Quyết định số 1175/QĐ-Trường Đại học Công nghệ Thông tin và Truyền thông ngày 30/10/2017 về công tác thực tập tốt nghiệp thay thế cho quyết định cũ nào. Các tài liệu được truy xuất chỉ bao gồm các quyết định khác như Quyết định số 256/QĐ-ĐHCNTT&TT thay thế Quyết định số 862/QĐ-ĐHCNTT&TT và Quyết định số 112/QĐ-ĐHCNTT&TT thay thế Quyết 
- **No Verifier:** Dựa trên các văn bản quy chế và quyết định được truy xuất từ hệ thống, hiện tại không có dữ liệu hoặc điều khoản nào trong các đoạn trích đề cập đến việc Quyết định số 1175/QĐ-ĐHCNTT&TT ngày 30/10/2017 về công tác thực tập tốt nghiệp thay thế cho quyết định nào trước đó của Trường Đại học Công nghệ Thông tin và Truyền thông Thái Nguyên.
- **Full System (Ours):** Dựa trên kết quả tra cứu các văn bản quy chế hiện có trong hệ thống dữ liệu của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), tôi xin phản hồi câu hỏi của bạn như sau:

Hiện tại, hệ thống **không có bằng chứng hoặc thông tin xác nhận** Quyết định số 1175/QĐ-ĐHCNTT&TT ngày 30/10/2017 thay thế cho văn bản quy định nào trước đó. Các tài liệu được truy xuất liên quan đến Quyết định 1175 chỉ bao gồm các mẫu biểu phục vụ công tác thực tập tốt nghiệp và các điều khoản về cam kết hợp tác, không chứa nội dung bãi bỏ hoặc thay thế văn bản cũ `[1175/QĐ-ĐHCNTT&TT - Điều 5, Khoản 1]`.

**Lưu ý cho sinh viên:**
*   Nếu bạn cần xác minh chính xác về lịch sử ban hành hoặc hiệu lực của văn bản n
