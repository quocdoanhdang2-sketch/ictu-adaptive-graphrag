# Phân Tích Lỗi (Error Analysis — Top 10 Câu Điểm Thấp Nhất)

Danh sách các câu hỏi đạt điểm trung bình (`answer_correctness`, `faithfulness`) thấp nhất trên cấu hình `full_system` để phục vụ phân tích nguyên nhân trong báo cáo nghiên cứu.

| # | ID | Nhóm | Strategy | Retry | Conf. | Faith. | Correct. | Nguyên nhân gợi ý |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `ICTU_QA_007` | `cross_reference` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 2 | `ICTU_QA_026` | `simple_lookup` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 3 | `ICTU_QA_067` | `cross_reference` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 4 | `ICTU_QA_068` | `multi_condition_calc` | `DEEP_HYPOTHESIS` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 5 | `ICTU_QA_069` | `exception_temporal` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 6 | `ICTU_QA_070` | `multi_turn_context` | `HYBRID_SEARCH` | 1 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 7 | `ICTU_QA_071` | `simple_lookup` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 8 | `ICTU_QA_072` | `cross_reference` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 9 | `ICTU_QA_073` | `multi_condition_calc` | `DEEP_HYPOTHESIS` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 10 | `ICTU_QA_074` | `exception_temporal` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |

---

## Chi tiết từng trường hợp

### 1. `ICTU_QA_007` (`cross_reference`)
- **Câu hỏi:** Khi sinh viên xin nghỉ học tạm thời vì nhu cầu cá nhân theo Điều 14, thời gian nghỉ này được tính vào đâu theo quy định của trường?
- **Ground Truth:** Thời gian nghỉ học tạm thời vì nhu cầu cá nhân phải được tính vào thời gian học chính thức quy định tại khoản 3 Điều 7 của quy định này (thời gian tối đa hoàn thành chương trình).
- **System Answer:** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông ICTU, khi sinh viên xin nghỉ học tạm thời vì nhu cầu cá nhân (hoặc vì lý do cá nhân khác), thời gian nghỉ này **bắt buộc phải được tính vào thời gian học chính thức** của chương trình đào tạo `[1117/QĐ-ĐHCNTT&TT - Điều 14, Khoản 1]`, `[Quyết định Về việc ban hành Quy chế đào tạo đại học và cao đẳng hệ chính quy theo hệ thống tín 
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 2. `ICTU_QA_026` (`simple_lookup`)
- **Câu hỏi:** Quyết định số 1146/QĐ-ĐHCNTT&TT quy định về vấn đề gì?
- **Ground Truth:** Quyết định này ban hành Quy định cấp phát và sử dụng thẻ sinh viên đối với sinh viên trong thời gian học tập, rèn luyện tại Trường Đại học Công nghệ Thông tin và Truyền thông.
- **System Answer:** Dựa trên cơ sở dữ liệu hiện tại của hệ thống quy chế Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), **không có tài liệu hay điều khoản nào** chứa thông tin về nội dung của **Quyết định số 1146/QĐ-ĐHCNTT&TT**. 

Do đó, hệ thống chưa đủ căn cứ trực tiếp để kết luận quyết định này quy định về vấn đề gì.

**Hướng dẫn hỗ trợ sinh viên:**
* Nếu bạn cần tra cứu các quyết định hoặc quy định cụ
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 3. `ICTU_QA_067` (`cross_reference`)
- **Câu hỏi:** Sinh viên học theo tiến độ chậm có được kéo dài thời gian học vượt quá thời gian tối đa của sinh viên bình thường không?
- **Ground Truth:** Không. Thời gian cho toàn khóa học đối với sinh viên học theo tiến độ chậm không được vượt quá thời gian tối đa được phép học đối với sinh viên học theo tiến độ bình thường (bao gồm thời gian quy định cho chương trình cộng với thời gian tối đa được phép tạm ngừng học theo quy định).
- **System Answer:** Tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), quy định về thời gian học tập đối với sinh viên được thực hiện như sau:

1. **Giới hạn thời gian:** Sinh viên học theo tiến độ chậm **không được phép** kéo dài thời gian học vượt quá thời gian tối đa quy định đối với sinh viên học theo tiến độ bình thường `[580/QĐ-ĐHCNTT&TT - Điều 3, Khoản 6]`.

2. **Thời gian tối đa:** Thời gian tối đ
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 4. `ICTU_QA_068` (`multi_condition_calc`)
- **Câu hỏi:** Theo Điều 6 Quyết định số 488/QĐ-ĐHCNTT&TT, sinh viên đạt GPA học kỳ 3.68, điểm rèn luyện 91, đăng ký 16 tín chỉ lần đầu không có điểm F nhưng học kỳ trước đã bị kỷ luật mức cảnh cáo thì kỳ này có được xét HB KKHT không?
- **Ground Truth:** Không đủ điều kiện xét HB KKHT trong kỳ này. Theo Khoản 4 Điều 6 Quyết định số 488/QĐ-ĐHCNTT&TT, nếu sinh viên bị kỷ luật từ mức cảnh cáo trở lên thì học kỳ tiếp theo sẽ không được xét cấp HB KKHT, dù GPA (3.68) và ĐRL (91) đạt mức Xuất sắc.
- **System Answer:** Chào bạn, với tư cách là Tổng Kiểm Chứng Viên Pháp Lý của hệ thống, tôi xin giải đáp thắc mắc của bạn như sau:

Dựa trên các quy định hiện hành tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), sinh viên **không đủ điều kiện** để được xét học bổng khuyến khích học tập (HB KKHT) trong học kỳ này.

**Lý do cụ thể:**
Mặc dù bạn đã đáp ứng các tiêu chí về học tập (GPA 3.68, không có điểm 
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 5. `ICTU_QA_069` (`exception_temporal`)
- **Câu hỏi:** Trong trường hợp doanh nghiệp không có đủ trang thiết bị phần cứng hoặc phần mềm, họ có được miễn trừ nghĩa vụ chia sẻ cơ sở vật chất cho sinh viên theo quy định tại Điều 3 không?
- **Ground Truth:** Không. Quy định tại Điều 3, Khoản 2, điểm b không nêu bất kỳ trường hợp ngoại lệ nào về việc miễn trừ nghĩa vụ chia sẻ cơ sở vật chất, trang thiết bị phần cứng, phần mềm của doanh nghiệp đối với các học phần được tổ chức đào tạo tại doanh nghiệp.
- **System Answer:** Chào bạn, dựa trên các quy định hiện hành của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), tôi xin giải đáp thắc mắc của bạn như sau:

Theo quy định tại **Quyết định số 1117/QĐ-ĐHCNTT&TT ngày 25/11/2019** về việc đào tạo trình độ đại học áp dụng cơ chế đặc thù, doanh nghiệp đối tác có trách nhiệm phối hợp với nhà trường trong công tác đào tạo. Cụ thể:

*   **Nghĩa vụ của doanh nghiệp
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 6. `ICTU_QA_070` (`multi_turn_context`)
- **Câu hỏi:** Vậy với trường hợp này, em cần đảm bảo những điều kiện gì về điểm số và khối lượng học phần để được tiếp tục học lên năm sau?
- **Ground Truth:** Để tiếp tục theo học năm kế tiếp trong trường hợp trên, sinh viên phải đồng thời thỏa mãn hai ngưỡng: điểm trung bình chung năm học đạt tối thiểu 5,00 (thang 10) và tổng số đơn vị học trình của các học phần bị điểm dưới 5 không vượt quá 25 đơn vị học trình.
- **System Answer:** Chào bạn, với câu hỏi về điều kiện điểm số và khối lượng học phần để sinh viên hệ cơ chế đặc thù K21 tiếp tục học lên năm sau, Tổng Kiểm Chứng Viên Pháp Lý xin phản hồi như sau:

Hiện tại, trong các văn bản quy chế đào tạo hệ cơ chế đặc thù của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) được cung cấp, **chưa có thông tin cụ thể** quy định về ngưỡng điểm số hoặc khối lượng học phần t
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 7. `ICTU_QA_071` (`simple_lookup`)
- **Câu hỏi:** Quyết định số 58/2007/QĐ-BGDĐT của Bộ Giáo dục và Đào tạo ban hành kèm theo quy định về nội dung gì?
- **Ground Truth:** Quyết định này ban hành kèm theo Quy định về hồ sơ học sinh, sinh viên và ứng dụng công nghệ thông tin trong quản lý hồ sơ học sinh, sinh viên.
- **System Answer:** Chào bạn, với tư cách là Tổng Kiểm Chứng Viên Pháp Lý của hệ thống ICTU, tôi xin phản hồi câu hỏi của bạn như sau:

Hiện tại, trong cơ sở dữ liệu quy chế của nhà trường, **không có thông tin hoặc văn bản nào xác định nội dung của Quyết định số 58/2007/QĐ-BGDĐT**.

Các văn bản quy phạm pháp luật liên quan đến giáo dục đại học giai đoạn năm 2007 mà hệ thống đang lưu trữ chủ yếu bao gồm:
*   **Quyết 
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 8. `ICTU_QA_072` (`cross_reference`)
- **Câu hỏi:** Thời gian tối đa để em hoàn thành chương trình thứ hai khi học cùng lúc hai chương trình được quy định như thế nào?
- **Ground Truth:** Thời gian tối đa được phép học đối với sinh viên đăng ký học đồng thời hai chương trình là thời gian tối đa quy định cho chương trình thứ nhất, cụ thể là không quá một năm đối với chương trình dưới 3 năm, không quá hai năm đối với chương trình từ 3 đến dưới 5 năm, và không quá 3 năm đối với chương trình từ 5 đến 6 năm.
- **System Answer:** Chào bạn, với tư cách là Tổng Kiểm Chứng Viên Pháp Lý của hệ thống ICTU, tôi xin giải đáp thắc mắc của bạn như sau:

Theo quy định hiện hành tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), thời gian tối đa để sinh viên hoàn thành chương trình đào tạo thứ hai khi học cùng lúc hai chương trình được xác định như sau:

**Thời gian tối đa được phép học đối với sinh viên học cùng lúc hai 
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 9. `ICTU_QA_073` (`multi_condition_calc`)
- **Câu hỏi:** Theo Quyết định số 112/QĐ-ĐHCNTT&TT, sinh viên là Lớp trưởng hoàn thành tốt nhiệm vụ (+10đ Điều 8), tham gia 01 lần hiến máu tình nguyện (+20đ Điều 7), đạt điểm học tập và nội quy 45 điểm, HĐNK 15 điểm nhưng bị trừ 10 điểm do phát ngôn không chuẩn mực trên mạng xã hội thì tổng ĐRL là bao nhiêu và xếp loại gì?
- **Ground Truth:** Tổng điểm rèn luyện là 80 điểm, xếp loại Tốt (80 - 89 điểm). Cụ thể theo Biểu đánh giá 01 Quyết định số 112/QĐ-ĐHCNTT&TT: tổng điểm các mục đạt 45 + 15 + 20 + 10 = 90 điểm, sau khi trừ 10 điểm tại mục II Điều 7 (01 lần phát ngôn không chuẩn mực trên mạng xã hội) còn 80 điểm.
- **System Answer:** Chào bạn, dựa trên các quy định hiện hành của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), tôi xin giải đáp thắc mắc của bạn như sau:

### 1. Tính toán tổng điểm rèn luyện
Theo quy định, điểm rèn luyện của sinh viên được đánh giá trên thang điểm 100 `[Quyết định 112/QĐ-ĐHCNTT&TT - Điều 3, Khoản 2]`. Dựa trên các thông tin bạn cung cấp, tổng điểm rèn luyện được tính như sau:

*   **Đi
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 10. `ICTU_QA_074` (`exception_temporal`)
- **Câu hỏi:** Ngoài việc cử chuyên gia tham gia giảng dạy và hướng dẫn thực hành, doanh nghiệp có phải thực hiện thêm nghĩa vụ nào khác đối với sinh viên theo học tại doanh nghiệp không?
- **Ground Truth:** Ngoài việc cử chuyên gia giảng dạy và hướng dẫn, doanh nghiệp còn có trách nhiệm phối hợp với nhà trường quản lý sinh viên theo học các học phần tại doanh nghiệp và tổ chức các khóa đào tạo bồi dưỡng, cập nhật kiến thức, kỹ năng cần thiết cho đội ngũ cán bộ của hai bên.
- **System Answer:** Chào bạn, với tư cách là Tổng Kiểm Chứng Viên Pháp Lý của ICTU, tôi xin giải đáp thắc mắc của bạn như sau:

Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), ngoài việc cử chuyên gia tham gia giảng dạy và hướng dẫn thực hành, doanh nghiệp còn có các nghĩa vụ phối hợp quan trọng sau đây:

**1. Đối với công tác đào tạo và phối hợp chung:**
*   **Chia sẻ nguồn lực:** Doanh 
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)
