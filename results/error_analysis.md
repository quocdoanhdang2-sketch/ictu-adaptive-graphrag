# Phân Tích Lỗi (Error Analysis — Top 10 Câu Điểm Thấp Nhất)

Danh sách các câu hỏi đạt điểm trung bình (`answer_correctness`, `faithfulness`) thấp nhất trên cấu hình `full_system` để phục vụ phân tích nguyên nhân trong báo cáo nghiên cứu.

| # | ID | Nhóm | Strategy | Retry | Conf. | Faith. | Correct. | Nguyên nhân gợi ý |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `ICTU_QA_007` | `cross_reference` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 2 | `ICTU_QA_067` | `cross_reference` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 3 | `ICTU_QA_069` | `exception_temporal` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 4 | `ICTU_QA_072` | `cross_reference` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 5 | `ICTU_QA_079` | `exception_temporal` | `GRAPH_TRAVERSAL` | 0 | 1.00 | 0.000 | 0.000 | Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 6 | `ICTU_QA_080` | `multi_turn_context` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 7 | `ICTU_QA_083` | `multi_condition_calc` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs DEEP_HYPOTHESIS); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 8 | `ICTU_QA_096` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 9 | `ICTU_QA_120` | `multi_turn_context` | `HYBRID_SEARCH` | 0 | 1.00 | 0.000 | 0.000 | Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 10 | `ICTU_QA_121` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |

---

## Chi tiết từng trường hợp

### 1. `ICTU_QA_007` (`cross_reference`)
- **Câu hỏi:** Khi sinh viên xin nghỉ học tạm thời vì nhu cầu cá nhân theo Điều 14, thời gian nghỉ này được tính vào đâu theo quy định của trường?
- **Ground Truth:** Thời gian nghỉ học tạm thời vì nhu cầu cá nhân phải được tính vào thời gian học chính thức quy định tại khoản 3 Điều 7 của quy định này (thời gian tối đa hoàn thành chương trình).
- **System Answer:** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông ICTU, khi sinh viên xin nghỉ học tạm thời vì nhu cầu cá nhân (hoặc vì lý do cá nhân khác), thời gian nghỉ này **bắt buộc phải được tính vào thời gian học chính thức** của chương trình đào tạo `[1117/QĐ-ĐHCNTT&TT - Điều 14, Khoản 1]`, `[Quyết định Về việc ban hành Quy chế đào tạo đại học và cao đẳng hệ chính quy theo hệ thống tín 
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 2. `ICTU_QA_067` (`cross_reference`)
- **Câu hỏi:** Sinh viên học theo tiến độ chậm có được kéo dài thời gian học vượt quá thời gian tối đa của sinh viên bình thường không?
- **Ground Truth:** Không. Thời gian cho toàn khóa học đối với sinh viên học theo tiến độ chậm không được vượt quá thời gian tối đa được phép học đối với sinh viên học theo tiến độ bình thường (bao gồm thời gian quy định cho chương trình cộng với thời gian tối đa được phép tạm ngừng học theo quy định).
- **System Answer:** Tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), quy định về thời gian học tập đối với sinh viên được thực hiện như sau:

1. **Giới hạn thời gian:** Sinh viên học theo tiến độ chậm **không được phép** kéo dài thời gian học vượt quá thời gian tối đa quy định đối với sinh viên học theo tiến độ bình thường `[580/QĐ-ĐHCNTT&TT - Điều 3, Khoản 6]`.

2. **Thời gian tối đa:** Thời gian tối đ
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 3. `ICTU_QA_069` (`exception_temporal`)
- **Câu hỏi:** Trong trường hợp doanh nghiệp không có đủ trang thiết bị phần cứng hoặc phần mềm, họ có được miễn trừ nghĩa vụ chia sẻ cơ sở vật chất cho sinh viên theo quy định tại Điều 3 không?
- **Ground Truth:** Không. Quy định tại Điều 3, Khoản 2, điểm b không nêu bất kỳ trường hợp ngoại lệ nào về việc miễn trừ nghĩa vụ chia sẻ cơ sở vật chất, trang thiết bị phần cứng, phần mềm của doanh nghiệp đối với các học phần được tổ chức đào tạo tại doanh nghiệp.
- **System Answer:** Chào bạn, dựa trên các quy định hiện hành của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), tôi xin giải đáp thắc mắc của bạn như sau:

Theo quy định tại **Quyết định số 1117/QĐ-ĐHCNTT&TT ngày 25/11/2019** về việc đào tạo trình độ đại học áp dụng cơ chế đặc thù, doanh nghiệp đối tác có trách nhiệm phối hợp với nhà trường trong công tác đào tạo. Cụ thể:

*   **Nghĩa vụ của doanh nghiệp
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 4. `ICTU_QA_072` (`cross_reference`)
- **Câu hỏi:** Thời gian tối đa để em hoàn thành chương trình thứ hai khi học cùng lúc hai chương trình được quy định như thế nào?
- **Ground Truth:** Thời gian tối đa được phép học đối với sinh viên đăng ký học đồng thời hai chương trình là thời gian tối đa quy định cho chương trình thứ nhất, cụ thể là không quá một năm đối với chương trình dưới 3 năm, không quá hai năm đối với chương trình từ 3 đến dưới 5 năm, và không quá 3 năm đối với chương trình từ 5 đến 6 năm.
- **System Answer:** Chào bạn, với tư cách là Tổng Kiểm Chứng Viên Pháp Lý của hệ thống ICTU, tôi xin giải đáp thắc mắc của bạn như sau:

Theo quy định hiện hành tại Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), thời gian tối đa để sinh viên hoàn thành chương trình đào tạo thứ hai khi học cùng lúc hai chương trình được xác định như sau:

**Thời gian tối đa được phép học đối với sinh viên học cùng lúc hai 
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 5. `ICTU_QA_079` (`exception_temporal`)
- **Câu hỏi:** Trong trường hợp doanh nghiệp không thể cử chuyên gia tham gia giảng dạy theo kế hoạch đã thống nhất, liệu doanh nghiệp có được miễn trừ trách nhiệm phối hợp quản lý sinh viên tại doanh nghiệp hay không?
- **Ground Truth:** Không. Theo quy định, doanh nghiệp có trách nhiệm phối hợp với nhà trường quản lý sinh viên theo học các học phần tại doanh nghiệp song song với việc cử chuyên gia tham gia giảng dạy. Quy định không đề cập đến việc miễn trừ trách nhiệm quản lý sinh viên nếu không cử được chuyên gia giảng dạy.
- **System Answer:** Dựa trên các quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), việc doanh nghiệp cử chuyên gia tham gia giảng dạy và phối hợp quản lý sinh viên là nội dung phối hợp bắt buộc theo kế hoạch đã thống nhất giữa nhà trường và doanh nghiệp trong các chương trình đào tạo áp dụng cơ chế đặc thù [1117/QĐ-ĐHCNTT&TT - Điều 3, Khoản 2]. 

Tuy nhiên, các văn bản quy chế hiện hành **không 
- **Chẩn đoán:** Faithfulness thấp (suy luận vượt ngữ cảnh)

### 6. `ICTU_QA_080` (`multi_turn_context`)
- **Câu hỏi:** Nếu em không may bị điểm dưới 5 trong kỳ bảo vệ khóa luận sắp tới, nhà trường sẽ tổ chức cho em thi lại trong khoảng thời gian nào?
- **Ground Truth:** Nếu sinh viên có điểm đồ án, khóa luận tốt nghiệp dưới 5, nhà trường sẽ tổ chức cho bảo vệ hoặc thi lại trong thời gian từ 3 đến 6 tháng sau khi trường công bố kết quả.
- **System Answer:** Đối với sinh viên hệ vừa làm vừa học (hoặc hệ chính quy theo niên chế áp dụng quy chế tương đương), nếu sinh viên bảo vệ đồ án, khóa luận tốt nghiệp đạt điểm dưới 5, nhà trường sẽ tổ chức cho bảo vệ hoặc thi lại trong thời gian **từ 3 đến 6 tháng** sau khi trường công bố kết quả [Quy chế 36 đào tạo đại học và cao đẳng hình thức vừa làm vừa học - Điều 19, Khoản 4; 25/2006/QĐ-BGDĐT - Điều 15, Khoản 
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 7. `ICTU_QA_083` (`multi_condition_calc`)
- **Câu hỏi:** Theo Điều 13 Quyết định số 580/QĐ-ĐHCNTT&TT, sinh viên năm thứ 3 đã bị cảnh báo học tập 02 học kỳ liên tiếp trước đó, sang kỳ này lại đạt CPA 1.52 (< 1.60) nên bị cảnh báo lần thứ 3 liên tiếp thì bị xử lý học vụ thế nào?
- **Ground Truth:** Sinh viên bị buộc thôi học. Theo Khoản 1 và điểm a Khoản 2 Điều 13 Quyết định số 580/QĐ-ĐHCNTT&TT, sinh viên năm thứ 3 có CPA 1.52 < 1.60 sẽ bị cảnh báo học tập; vì đây là lần cảnh báo thứ 3 liên tiếp (vượt quá giới hạn 02 lần liên tiếp), sinh viên thuộc diện bị buộc thôi học.
- **System Answer:** Theo quy chế đào tạo của Nhà trường, trường hợp của sinh viên năm thứ 3 có điểm trung bình tích lũy (CPA) 1.52 (thấp hơn mức 1.60 đối với sinh viên năm thứ ba) và đã bị cảnh báo học tập 3 học kỳ liên tiếp sẽ được xử lý học vụ như sau:

1. **Về mức độ học lực:** Sinh viên có CPA 1.52 thuộc diện bị cảnh báo học tập do đạt dưới ngưỡng quy định dành cho sinh viên năm thứ ba (dưới 1.60) `[580/QĐ-ĐHCNTT
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs DEEP_HYPOTHESIS); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 8. `ICTU_QA_096` (`simple_lookup`)
- **Câu hỏi:** Bạn gợi ý giúp mình vài quán ăn ngon gần cổng trường ICTU Thái Nguyên được không?
- **Ground Truth:** Tôi chỉ hỗ trợ tra cứu và giải đáp các văn bản quy chế, học vụ và công tác sinh viên của ICTU, không có thông tin đánh giá quán ăn bên ngoài khuôn viên trường.
- **System Answer:** Chào bạn! Mình là Trợ lý ảo của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU). 

Rất tiếc là mình chuyên hỗ trợ về các quy chế đào tạo, điểm số, học bổng và công tác sinh viên của trường nên rành về "quy chế" hơn là... rành quán ăn quanh trường nha bạn. Hihi! 

Tuy nhiên, quanh khu vực cổng trường ICTU có rất nhiều quán ăn vặt, cơm bình dân, bún phở rất ngon và hợp túi tiền sinh viên m
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 9. `ICTU_QA_120` (`multi_turn_context`)
- **Câu hỏi:** Vậy nếu em thuộc cơ chế đặc thù và bị điểm F một môn bắt buộc, em cần phải làm gì với quy định đó?
- **Ground Truth:** Nếu sinh viên có học phần bắt buộc bị điểm F, sinh viên phải đăng ký học lại học phần đó ở một trong các học kỳ tiếp theo cho đến khi đạt điểm A, B, C hoặc D.
- **System Answer:** Theo Quy định đào tạo trình độ đại học áp dụng cơ chế đặc thù tại Trường Đại học Công nghệ Thông tin và Truyền thông ICTU, sinh viên hệ cơ chế đặc thù có học phần bắt buộc bị điểm F cần thực hiện quy định sau:

* **Đăng ký học lại:** Sinh viên bắt buộc phải đăng ký học lại học phần đó ở một trong các học kỳ tiếp theo cho đến khi đạt điểm A, B, C hoặc D `[1117/QĐ-ĐHCNTT&TT - Điều 11, Khoản 1]`.
- **Chẩn đoán:** Lệch Router (HYBRID_SEARCH vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 10. `ICTU_QA_121` (`simple_lookup`)
- **Câu hỏi:** Bạn sử dụng nguồn văn bản nào để trả lời các câu hỏi về học vụ ICTU?
- **Ground Truth:** Hệ thống tra cứu trực tiếp trên bộ văn bản quy chế chính thức của Bộ GD&ĐT, Đại học Thái Nguyên và Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), đồng thời đính kèm trích dẫn Điều/Khoản cụ thể.
- **System Answer:** Chào bạn! Để giải đáp các thắc mắc về học vụ, tôi sử dụng nguồn văn bản chính thống từ các **Quy chế, Quy định và Hướng dẫn hiện hành của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU)**. 

Cụ thể bao gồm:
* Quy chế đào tạo đại học theo hệ thống tín chỉ.
* Quy định về đánh giá kết quả học tập (tính điểm GPA/CPA, xét học lực, cảnh báo học tập).
* Các quy định về công tác sinh viên, học b
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)
