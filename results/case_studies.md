# Phân Tích Tình Huống Tiêu Biểu (Qualitative Case Studies)

Tài liệu được trích xuất tự động từ `results/checkpoints/` nhằm minh họa định tính ưu thế của **Full Multi-Agent Adaptive GraphRAG** so với `Naive RAG` và `Adaptive GraphRAG (No Verifier)`.

---

## Case Study 1: Tự kiểm chứng & Sửa sai (Self-Correction via Retry Loop)

- **Mã câu hỏi:** `ICTU_QA_001` | **Nhóm:** `simple_lookup`
- **Câu hỏi:** Văn bằng đại học thứ hai được định nghĩa như thế nào theo quy định của trường?
- **Ground Truth:** Văn bằng đại học thứ hai là văn bằng cấp cho những người đã có ít nhất một bằng tốt nghiệp đại học, sau khi hoàn thành đầy đủ chương trình đào tạo đại học của ngành đào tạo mới, có đủ điều kiện để công nhận và cấp bằng tốt nghiệp đại học.
- **Chiến lược Router:** `HYBRID_SEARCH` | **Retry:** `1/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.000 | 3.17 |
| Adaptive GraphRAG (No Verifier) | 0.000 | 0.000 | 5.64 |
| **Full System (Ours)** | 0.000 | 0.000 | 36.21 |

### So sánh câu trả lời
- **Naive RAG:** Theo quy định của trường, văn bằng đại học thứ hai được định nghĩa là văn bằng cấp cho những người đã có ít nhất một bằng tốt nghiệp đại học, sau khi hoàn thành đầy đủ chương trình đào tạo đại học của ngành đào tạo mới, có đủ điều kiện để công nhận và cấp bằng tốt nghiệp đại học.
- **No Verifier:** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), việc đào tạo để cấp bằng tốt nghiệp đại học thứ hai được thực hiện dựa trên phương thức, hệ và hình thức học cụ thể mà người học đăng ký. Người học sẽ tuân thủ các quy chế hiện hành về tổ chức đào tạo, kiểm tra, thi và công nhận tốt nghiệp tương ứng với hình thức học đó (bao gồm hình thức vừa làm vừa học, hình thức từ xa/tự học có hướng dẫn, hoặc hình thức tập trung liên tục tại trường). Sau khi hoàn thành chương trình 
- **Full System (Ours):** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), văn bằng đại học thứ hai được định nghĩa và quy định như sau:

1. **Định nghĩa:** Văn bằng đại học thứ hai là văn bằng được cấp cho những người đã có ít nhất một bằng tốt nghiệp đại học, sau khi họ hoàn thành đầy đủ chương trình đào tạo đại học của ngành đào tạo mới và đáp ứng đủ các điều kiện để được công nhận cũng như cấp bằng tốt nghiệp đại học [Qui định về đào tạo để cấp bằng tốt nghiệp đại học thứ hai - Điều 1, Khoản 1].

2. **Quy định về văn bằng:** Trên văn bằng tốt nghiệp đại học thứ hai, nhà trường sẽ ghi rõ hình thức đào tạo. Ngoài ra, dưới dòng chữ "Bằng tốt nghiệp đại học" sẽ có thêm dòng chữ "(Bằng thứ 

---

## Case Study 2: Hội thoại Đa lượt & Hồ sơ Người dùng (Multi-turn Context)

- **Mã câu hỏi:** `ICTU_QA_145` | **Nhóm:** `multi_turn_context`
- **Câu hỏi:** Nếu em thuộc trường hợp bị buộc thôi học đó, em có thể xin chuyển sang hệ đào tạo thấp hơn được không?
- **Ground Truth:** Có, nếu bạn bị buộc thôi học thuộc quy định tại điểm a, b khoản 2 Điều 15, bạn có nguyện vọng xét chuyển qua các chương trình đào tạo có trình độ thấp hơn thì nhà trường sẽ báo cáo Giám đốc Đại học Thái Nguyên xem xét và giải quyết.
- **Chiến lược Router:** `HYBRID_SEARCH` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.000 | 37.41 |
| Adaptive GraphRAG (No Verifier) | 0.000 | 0.000 | 13.08 |
| **Full System (Ours)** | 0.000 | 0.000 | 10.52 |

### So sánh câu trả lời
- **Naive RAG:** Theo quy định, nếu sinh viên thuộc diện bị buộc thôi học (đối với một số trường hợp nhất định như điểm trung bình chung học tập thấp hoặc hết thời gian học tối đa), sinh viên có quyền xin xét chuyển sang các chương trình đào tạo ở trình độ thấp hơn hoặc chương trình giáo dục thường xuyên tương ứng tại trường hoặc trường khác, đồng thời được bảo lưu một phần kết quả học tập cũ tùy thuộc vào quyết định xem xét cụ thể của Hiệu trưởng.
- **No Verifier:** Sinh viên hệ cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) nếu thuộc trường hợp bị buộc thôi học hoàn toàn có quyền xin xét chuyển qua các chương trình đào tạo có trình độ thấp hơn. Cụ thể, nếu sinh viên bị buộc thôi học thuộc các điểm a, b khoản 2 của Điều 15 và có nguyện vọng xét chuyển qua các chương trình đào tạo có trình độ thấp hơn, nhà trường sẽ tiến hành báo cáo Giám đốc Đại học Thái Nguyên để xem xét và giải quyết.
- **Full System (Ours):** Đối với sinh viên hệ cơ chế đặc thù, nếu bị buộc thôi học thuộc các trường hợp quy định tại điểm a, b khoản 2 của Điều 15 mà có nguyện vọng xét chuyển qua các chương trình đào tạo có trình độ thấp hơn, nhà trường sẽ báo cáo Giám đốc Đại học Thái Nguyên xem xét và giải quyết [1117/QĐ-ĐHCNTT&TT - Điều 15, Khoản 3]. 

Nếu bạn cần hỗ trợ thêm về thủ tục hoặc quy trình nộp đơn, vui lòng liên hệ trực tiếp với Phòng Đào tạo hoặc Phòng Công tác HSSV ICTU để được hướng dẫn chi tiết.

---

## Case Study 3: Ngoại lệ & Hiệu lực Văn bản (Temporal / Exception Graph Traversal)

- **Mã câu hỏi:** `ICTU_QA_004` | **Nhóm:** `exception_temporal`
- **Câu hỏi:** Quyết định ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường ĐH CNTT&TT có hiệu lực từ thời điểm nào?
- **Ground Truth:** Quyết định bắt đầu có hiệu lực kể từ ngày ký.
- **Chiến lược Router:** `HYBRID_SEARCH` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.000 | 1.81 |
| Adaptive GraphRAG (No Verifier) | 0.000 | 0.000 | 7.66 |
| **Full System (Ours)** | 0.000 | 0.000 | 15.11 |

### So sánh câu trả lời
- **Naive RAG:** Hiện tại hệ thống chưa tìm thấy văn bản quy chế hoặc điều khoản cụ thể trong cơ sở dữ liệu để xác định chính xác thời điểm có hiệu lực của Quyết định ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU).
- **No Verifier:** Quyết định số 1117/QĐ-ĐHCNTT&TT về việc ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông được ký ngày 25 tháng 11 năm 2019. Mặc dù văn bản không nêu rõ ngày hiệu lực cụ thể trong các điều khoản được trích dẫn, theo thông lệ văn bản hành chính tại Trường, quyết định này có hiệu lực kể từ ngày ký.
- **Full System (Ours):** Quyết định số 1117/QĐ-ĐHCNTT&TT về việc ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông được ký ban hành vào ngày 25 tháng 11 năm 2019 [1117/QĐ-ĐHCNTT&TT - Phần căn cứ].

**Lưu ý quan trọng:**
Trong văn bản Quyết định số 1117/QĐ-ĐHCNTT&TT được cung cấp, không có điều khoản quy định cụ thể về ngày bắt đầu có hiệu lực thi hành. Theo nguyên tắc văn bản hành chính thông thường tại Trường Đại học Công nghệ Thông tin và Truyền thông, văn bản thường có hiệu lực kể từ ngày ký.

Tuy nhiên, để đảm bảo tính chính xác tuyệt đối về thời điểm áp dụng cho các khóa học cụ thể, sinh viên nên liên hệ trực tiếp với **Phòng Đào tạo** của n
