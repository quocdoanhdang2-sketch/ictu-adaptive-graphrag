# Phân Tích Lỗi (Error Analysis — Top 10 Câu Điểm Thấp Nhất)

Danh sách các câu hỏi đạt điểm trung bình (`answer_correctness`, `faithfulness`) thấp nhất trên cấu hình `full_system` để phục vụ phân tích nguyên nhân trong báo cáo nghiên cứu.

| # | ID | Nhóm | Strategy | Retry | Conf. | Faith. | Correct. | Nguyên nhân gợi ý |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `ICTU_QA_064` | `exception_temporal` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Lệch Router (DIRECT vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 2 | `ICTU_QA_081` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 3 | `ICTU_QA_086` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 4 | `ICTU_QA_091` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 5 | `ICTU_QA_096` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 6 | `ICTU_QA_101` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 7 | `ICTU_QA_106` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 8 | `ICTU_QA_111` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 9 | `ICTU_QA_116` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |
| 10 | `ICTU_QA_126` | `simple_lookup` | `DIRECT` | 0 | 0.00 | 0.000 | 0.000 | Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh) |

---

## Chi tiết từng trường hợp

### 1. `ICTU_QA_064` (`exception_temporal`)
- **Câu hỏi:** Doanh nghiệp có bắt buộc phải tuyển dụng tất cả sinh viên tốt nghiệp các ngành công nghệ thông tin của trường hay không?
- **Ground Truth:** Không, doanh nghiệp chỉ cam kết tạo điều kiện tuyển dụng những sinh viên có trình độ chuyên môn đáp ứng được yêu cầu tuyển dụng của doanh nghiệp.
- **System Answer:** Không, doanh nghiệp không bắt buộc phải tuyển dụng tất cả sinh viên tốt nghiệp các ngành công nghệ thông tin của trường. Việc tuyển dụng phụ thuộc vào nhu cầu nhân sự và tiêu chí tuyển chọn riêng của từng doanh nghiệp.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Lệch Router (DIRECT vs GRAPH_TRAVERSAL); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 2. `ICTU_QA_081` (`simple_lookup`)
- **Câu hỏi:** Chào trợ lý ICTU, bạn có thể hỗ trợ sinh viên tra cứu những nhóm quy chế nào?
- **Ground Truth:** Chào bạn! Tôi là trợ lý tra cứu quy chế đào tạo và công tác sinh viên của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU). Tôi có thể hỗ trợ tra cứu học bổng KKHT, cảnh báo học vụ, điểm rèn luyện, học phí, thực tập và xét tốt nghiệp.
- **System Answer:** Tôi hỗ trợ tra cứu các nhóm quy chế chính tại ICTU bao gồm: quy chế đào tạo đại học, quy định về công tác sinh viên, học phí, học bổng, thi cử và các thủ tục hành chính liên quan. Bạn có thể đặt câu hỏi cụ thể về bất kỳ quy định nào trong các lĩnh vực này để được hỗ trợ.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 3. `ICTU_QA_086` (`simple_lookup`)
- **Câu hỏi:** Xin chào! Mình là tân sinh viên K24 ICTU, mình cần hỏi về quy chế trường thì bắt đầu như thế nào?
- **Ground Truth:** Chào mừng tân sinh viên K24 đến với ICTU! Bạn chỉ cần đặt câu hỏi trực tiếp bằng tiếng Việt kèm thông tin hệ đào tạo hoặc chỉ số GPA/ĐRL/tín chỉ nếu cần tính toán điều kiện cụ thể.
- **System Answer:** Chào bạn, bạn có thể bắt đầu bằng cách truy cập trang web chính thức của trường tại địa chỉ **https://ictu.edu.vn/**, mục "Sinh viên" hoặc "Quy chế - Quy định". Tại đây, nhà trường đã đăng tải đầy đủ các văn bản về đào tạo, công tác sinh viên và các quy định liên quan để bạn tra cứu.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 4. `ICTU_QA_091` (`simple_lookup`)
- **Câu hỏi:** Hôm nay thời tiết ở thành phố Thái Nguyên có mưa không bạn?
- **Ground Truth:** Xin lỗi, tôi là trợ lý chuyên biệt về quy chế đào tạo và công tác sinh viên ICTU nên không có dữ liệu dự báo thời tiết. Bạn vui lòng kiểm tra trên ứng dụng thời tiết nhé.
- **System Answer:** Xin lỗi, tôi là Trợ lý Hỏi đáp Quy chế của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) và không có chức năng cập nhật thông tin thời tiết. Bạn vui lòng tra cứu trên các ứng dụng dự báo thời tiết chính thống để có thông tin chính xác nhất.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 5. `ICTU_QA_096` (`simple_lookup`)
- **Câu hỏi:** Bạn gợi ý giúp mình vài quán ăn ngon gần cổng trường ICTU Thái Nguyên được không?
- **Ground Truth:** Tôi chỉ hỗ trợ tra cứu và giải đáp các văn bản quy chế, học vụ và công tác sinh viên của ICTU, không có thông tin đánh giá quán ăn bên ngoài khuôn viên trường.
- **System Answer:** Khu vực gần cổng trường ICTU có một số quán ăn được sinh viên ưa chuộng như: cơm rang/phở tại các quán dọc đường Z115, quán bún đậu hoặc các tiệm đồ ăn vặt phía đối diện cổng chính. Bạn có thể đi dọc trục đường này để lựa chọn quán phù hợp với khẩu vị và nhu cầu của mình.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 6. `ICTU_QA_101` (`simple_lookup`)
- **Câu hỏi:** Giá vàng SJC hôm nay tăng hay giảm vậy trợ lý?
- **Ground Truth:** Xin lỗi, câu hỏi về giá vàng nằm ngoài phạm vi hỗ trợ của hệ thống hỏi đáp quy chế đào tạo ICTU.
- **System Answer:** Rất tiếc, tôi chỉ có chức năng hỗ trợ giải đáp các quy chế và thông tin liên quan đến Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU). Tôi không có thông tin về biến động giá vàng.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 7. `ICTU_QA_106` (`simple_lookup`)
- **Câu hỏi:** Bạn có thể viết giúp mình một bài thơ về mùa thu Thái Nguyên không?
- **Ground Truth:** Tôi là trợ lý hỏi đáp quy chế đào tạo và công tác sinh viên ICTU nên tập trung trả lời các thắc mắc về học vụ, học bổng, điểm rèn luyện và quy định nhà trường.
- **System Answer:** Rất tiếc, tôi là Trợ lý Hỏi đáp Quy chế của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) và chỉ hỗ trợ giải đáp các thông tin liên quan đến quy chế, quy định của nhà trường. Tôi không thực hiện các yêu cầu sáng tác văn học hay thơ ca.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 8. `ICTU_QA_111` (`simple_lookup`)
- **Câu hỏi:** Tỷ số trận bóng đá đêm qua giữa hai đội tuyển là bao nhiêu?
- **Ground Truth:** Xin lỗi, tôi không có dữ liệu thể thao hay tin tức thời sự. Tôi chỉ hỗ trợ giải đáp các quy định và quy chế đào tạo tại ICTU.
- **System Answer:** Tôi là Trợ lý Hỏi đáp Quy chế của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), tôi không có chức năng cập nhật thông tin về các trận đấu bóng đá. Vui lòng đặt câu hỏi liên quan đến quy chế, quy định đào tạo của nhà trường.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 9. `ICTU_QA_116` (`simple_lookup`)
- **Câu hỏi:** Cảm ơn trợ lý đã giải đáp rất chi tiết quy định vừa rồi nhé!
- **Ground Truth:** Không có gì! Nếu bạn còn thắc mắc nào về quy chế đào tạo, học bổng hay điểm rèn luyện tại ICTU, cứ nhắn cho tôi bất cứ lúc nào.
- **System Answer:** Không có chi, rất vui được hỗ trợ bạn. Nếu bạn cần tra cứu thêm thông tin về quy chế tại ICTU, hãy cứ đặt câu hỏi nhé!
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)

### 10. `ICTU_QA_126` (`simple_lookup`)
- **Câu hỏi:** Làm cách nào để cài đặt Windows 11 song song với Ubuntu trên laptop cá nhân?
- **Ground Truth:** Xin lỗi, hướng dẫn kỹ thuật cài đặt hệ điều hành nằm ngoài phạm vi quy chế đào tạo của hệ thống. Tôi chỉ hỗ trợ các câu hỏi về quy định học vụ và công tác sinh viên ICTU.
- **System Answer:** Việc cài đặt Windows 11 song song với Ubuntu là vấn đề kỹ thuật cá nhân, không thuộc phạm vi quy chế đào tạo hay quản lý của Trường ICTU. Bạn nên tham khảo các hướng dẫn kỹ thuật uy tín trên mạng hoặc liên hệ bộ phận hỗ trợ kỹ thuật CNTT nếu cần hỗ trợ về thiết bị trong khuôn khổ quy định của trường.
- **Chẩn đoán:** Truy xuất rỗng (chưa nạp văn bản nguồn); Faithfulness thấp (suy luận vượt ngữ cảnh)
