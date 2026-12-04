# Phân Tích Lỗi (Error Analysis — Top 10 Câu Điểm Thấp Nhất)

Danh sách các câu hỏi đạt điểm trung bình (`answer_correctness`, `faithfulness`) thấp nhất trên cấu hình `full_system` để phục vụ phân tích nguyên nhân trong báo cáo nghiên cứu.

| # | ID | Nhóm | Strategy | Retry | Conf. | Faith. | Correct. | Nguyên nhân gợi ý |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `ICTU_QA_001` | `simple_lookup` | `HYBRID_SEARCH` | 1 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 2 | `ICTU_QA_002` | `cross_reference` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 3 | `ICTU_QA_003` | `multi_condition_calc` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs DEEP_HYPOTHESIS); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 4 | `ICTU_QA_004` | `exception_temporal` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 5 | `ICTU_QA_005` | `multi_turn_context` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 6 | `ICTU_QA_006` | `simple_lookup` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 7 | `ICTU_QA_007` | `cross_reference` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 8 | `ICTU_QA_008` | `multi_condition_calc` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (GRAPH_TRAVERSAL vs DEEP_HYPOTHESIS); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 9 | `ICTU_QA_009` | `exception_temporal` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 10 | `ICTU_QA_010` | `multi_turn_context` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |

---

## Chi tiết từng trường hợp

### 1. `ICTU_QA_001` (`simple_lookup`)
- **Câu hỏi:** Văn bằng đại học thứ hai được định nghĩa như thế nào theo quy định của trường?
- **Ground Truth:** Văn bằng đại học thứ hai là văn bằng cấp cho những người đã có ít nhất một bằng tốt nghiệp đại học, sau khi hoàn thành đầy đủ chương trình đào tạo đại học của ngành đào tạo mới, có đủ điều kiện để công nhận và cấp bằng tốt nghiệp đại học.
- **System Answer:** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), văn bằng đại học thứ hai được định nghĩa và quy định như sau:

1. **Định nghĩa:** Văn bằng đại học thứ hai là văn bằng được cấp cho những người đã có ít nhất một bằng tốt nghiệp đại học, sau khi họ hoàn thành đầy đủ chương trình đào tạo đại học của ngành đào tạo mới và đáp ứng đủ các điều kiện để được công nhận cũng như c
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 2. `ICTU_QA_002` (`cross_reference`)
- **Câu hỏi:** Để được xin nghỉ học tạm thời vì nhu cầu cá nhân theo Điều 14, sinh viên phải đảm bảo các điều kiện về học tập và tích lũy như thế nào, đồng thời không được rơi vào những trường hợp bị buộc thôi học nào quy định tại Điều 15?
- **Ground Truth:** Theo Điều 14, sinh viên xin nghỉ học tạm thời vì nhu cầu cá nhân phải học ít nhất một học kỳ ở trường, đạt điểm trung bình chung tích lũy không dưới 2,00 và không rơi vào các trường hợp bị buộc thôi học quy định tại khoản 2 Điều 15 (gồm: có số lần cảnh báo kết quả học tập vượt quá 2 lần liên tiếp; vượt quá thời gian tối đa được phép học; bị kỷ luật lần thứ hai vì thi hộ/nhờ thi hộ hoặc bị xoá tên 
- **System Answer:** Chào bạn, dưới đây là thông tin quy định về việc nghỉ học tạm thời và buộc thôi học tại ICTU dựa trên các văn bản quy chế hiện hành:

### 1. Nghỉ học tạm thời (Điều 15 - Quy định 135/QĐ-ĐHTN)
Sinh viên được quyền làm đơn gửi Thủ trưởng đơn vị đào tạo xin nghỉ học tạm thời và bảo lưu kết quả trong các trường hợp sau:
*   **Các trường hợp được phép:**
    *   Được điều động vào lực lượng vũ trang.
 
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 3. `ICTU_QA_003` (`multi_condition_calc`)
- **Câu hỏi:** Em là sinh viên hệ chính quy đào tạo theo hệ thống học chế tín chỉ cơ chế đặc thù khóa tuyển sinh mới của Trường Đại học Công nghệ Thông tin và Truyền thông, vậy quy định đào tạo này có áp dụng cho em không?
- **Ground Truth:** Có. Quy định này áp dụng đối với sinh viên các khóa đào tạo đại học hệ chính quy theo hệ thống học chế tín chỉ áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông.
- **System Answer:** Chào bạn, với tư cách là Tổng Kiểm Chứng Viên Pháp Lý của hệ thống, tôi xin giải đáp thắc mắc của bạn như sau:

Sinh viên hệ chính quy đào tạo theo hệ thống học chế tín chỉ áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) **thuộc đối tượng áp dụng** của Quy định về đào tạo trình độ đại học áp dụng cơ chế đặc thù ban hành kèm theo Quyết định số 1117/QĐ-ĐHCNTT&TT.
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs DEEP_HYPOTHESIS); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 4. `ICTU_QA_004` (`exception_temporal`)
- **Câu hỏi:** Quyết định ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường ĐH CNTT&TT có hiệu lực từ thời điểm nào?
- **Ground Truth:** Quyết định bắt đầu có hiệu lực kể từ ngày ký.
- **System Answer:** Quyết định số 1117/QĐ-ĐHCNTT&TT về việc ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông được ký ban hành vào ngày 25 tháng 11 năm 2019 [1117/QĐ-ĐHCNTT&TT - Phần căn cứ].

**Lưu ý quan trọng:**
Trong văn bản Quyết định số 1117/QĐ-ĐHCNTT&TT được cung cấp, không có điều khoản quy định cụ thể về ngày bắt đầu có hiệu lực thi hành.
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 5. `ICTU_QA_005` (`multi_turn_context`)
- **Câu hỏi:** Thế còn trường hợp em muốn nghỉ vì nhu cầu cá nhân thì điều kiện và quy định ra sao?
- **Ground Truth:** Đối với trường hợp nghỉ học tạm thời vì nhu cầu cá nhân, sinh viên phải học ít nhất một học kỳ ở trường, không rơi vào các trường hợp bị buộc thôi học quy định tại khoản 2 Điều 15 và phải đạt điểm trung bình chung tích lũy không dưới 2,00. Thời gian nghỉ học tạm thời vì nhu cầu cá nhân phải được tính vào thời gian học chính thức quy định tại khoản 3 Điều 7.
- **System Answer:** Chào bạn, dựa trên các quy định hiện hành của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), dưới đây là thông tin chi tiết về việc nghỉ học tạm thời vì nhu cầu cá nhân dành cho sinh viên:

### 1. Điều kiện để được nghỉ học tạm thời vì nhu cầu cá nhân
Sinh viên muốn nghỉ học tạm thời vì nhu cầu cá nhân cần đáp ứng đầy đủ các điều kiện sau:
*   **Thời gian học tập:** Đã hoàn thành ít nh
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 6. `ICTU_QA_006` (`simple_lookup`)
- **Câu hỏi:** Quy định về công tác người học tại Trường Đại học Công nghệ Thông tin và Truyền thông được ban hành kèm theo văn bản nào?
- **Ground Truth:** Được ban hành kèm theo Quyết định số 256/QĐ-HCNTT-TT.
- **System Answer:** Quy định về công tác người học tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) được ban hành kèm theo **Quyết định số 256/QĐ-ĐHCNTT&TT ngày 14 tháng 4 năm 2023** của Hiệu trưởng Trường Đại học Công nghệ Thông tin và Truyền thông `[256/QĐ-ĐHCNTT&TT - Quy chế công tác người học]`.
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 7. `ICTU_QA_007` (`cross_reference`)
- **Câu hỏi:** Khi sinh viên xin nghỉ học tạm thời vì nhu cầu cá nhân theo Điều 14, thời gian nghỉ này được tính vào đâu theo quy định của trường?
- **Ground Truth:** Thời gian nghỉ học tạm thời vì nhu cầu cá nhân phải được tính vào thời gian học chính thức quy định tại khoản 3 Điều 7 của quy định này (thời gian tối đa hoàn thành chương trình).
- **System Answer:** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông ICTU, khi sinh viên xin nghỉ học tạm thời vì nhu cầu cá nhân (hoặc vì lý do cá nhân khác), thời gian nghỉ này **bắt buộc phải được tính vào thời gian học chính thức** của chương trình đào tạo `[1117/QĐ-ĐHCNTT&TT - Điều 14, Khoản 1]`, `[Quyết định Về việc ban hành Quy chế đào tạo đại học và cao đẳng hệ chính quy theo hệ thống tín 
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 8. `ICTU_QA_008` (`multi_condition_calc`)
- **Câu hỏi:** Em là sinh viên đang học học kỳ chính. Em đã đăng ký học phần từ đầu kỳ nhưng đến tuần thứ 3 em mới muốn làm thủ tục rút bớt học phần này thì có được phép không và nếu em không đi học nữa thì sẽ bị xử lý thế nào?
- **Ground Truth:** Sinh viên được phép rút bớt học phần vì thời điểm tuần thứ 3 nằm sau 2 tuần kể từ đầu học kỳ chính. Nếu sau thời hạn này mà sinh viên không đi học học phần đã đăng ký thì sẽ bị xem như tự ý bỏ học và phải nhận điểm F.
- **System Answer:** Dưới đây là tổng hợp quy chế chính thức của ICTU liên quan đến việc rút bớt học phần và xử lý khi sinh viên tự ý nghỉ học:

1. **Về việc rút bớt học phần vào tuần thứ 3:**
   * **Theo Quyết định số 135/QĐ-ĐHTN và Quyết định số 1117/QĐ-ĐHCNTT&TT:** Việc rút bớt học phần trong học kỳ chính được chấp nhận sau 2 tuần kể từ đầu học kỳ và không được muộn quá 4 tuần (hoặc theo quy định cụ thể của trường)
- **Chẩn đoán:** Lệch Router (GRAPH_TRAVERSAL vs DEEP_HYPOTHESIS); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 9. `ICTU_QA_009` (`exception_temporal`)
- **Câu hỏi:** Những ai chịu trách nhiệm thi hành Quyết định ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông?
- **Ground Truth:** Thủ trưởng các đơn vị và các cá nhân có liên quan trong trường chịu trách nhiệm thi hành Quyết định này.
- **System Answer:** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), những đối tượng chịu trách nhiệm thi hành Quyết định ban hành Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù bao gồm:

* **Thủ trưởng các đơn vị** thuộc trường.
* **Các cá nhân có liên quan** trong trường.

[1117/QĐ-ĐHCNTT&TT - Điều 3]
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 10. `ICTU_QA_010` (`multi_turn_context`)
- **Câu hỏi:** Thế thời gian nghỉ tạm thời vì nhu cầu cá nhân đó có được tính vào thời gian học chính thức hay không?
- **Ground Truth:** Với sinh viên năm 3 hệ cơ chế đặc thù, thời gian nghỉ học tạm thời vì nhu cầu cá nhân vẫn bị trừ vào quỹ thời gian học tập chính thức tối đa quy định tại Khoản 3 Điều 7 QĐ 1117/QĐ-ĐHCNTT&TT, không được cộng thêm thời gian như trường hợp nghỉ do nghĩa vụ quân sự hay ốm đau dài ngày.
- **System Answer:** Theo quy định tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), thời gian sinh viên nghỉ học tạm thời vì nhu cầu cá nhân **được tính** vào thời gian học chính thức [1117/QĐ-ĐHCNTT&TT - Điều 14, Khoản 1].

Cụ thể, đối với sinh viên hệ cơ chế đặc thù, quy chế quy định rõ: *“Thời gian nghỉ học tạm thời vì nhu cầu cá nhân phải được tính vào thời gian học chính thức quy định tại khoản 3 Đi
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)
