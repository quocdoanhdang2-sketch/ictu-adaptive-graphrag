# Trợ lý Hỏi Đáp Quy Chế ICTU (Multi-Agent Adaptive GraphRAG)

Chào mừng bạn đến với hệ thống tra cứu và lập luận quy chế **Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU — Đại học Thái Nguyên)**.

### Tính năng nổi bật
- **Định tuyến thích ứng (Adaptive Router)**: Tự động chọn chiến lược tra cứu tối ưu theo độ phức tạp câu hỏi và hồ sơ sinh viên.
- **Đồ thị Tri thức hợp nhất Neo4j 5.x**: Kết hợp tìm kiếm Vector, BM25 (RRF) và duyệt đồ thị tham chiếu chéo (`THAM_CHIEU`, `CO_NGOAI_LE`, `SUA_DOI_BO_SUNG`).
- **Kiểm chứng Giả thuyết (Hypothesis Verification)**: Tự động đối chiếu từng mệnh đề với nguyên văn điều khoản, kèm huy hiệu **Độ tin cậy (`Confidence Score`)** và trích dẫn chuẩn `[Tên Văn Bản - Điều X, Khoản Y]`.

> 💡 **Mẹo sử dụng:** Nhấn biểu tượng **Cài đặt (⚙)** cạnh ô nhập để chọn **Hệ đào tạo** (*Cơ chế đặc thù* / *Đại trà*), **Khóa sinh viên**, hoặc chuyển đổi nhanh giữa **Full Multi-Agent** và **Naive RAG** để so sánh trực tiếp!
