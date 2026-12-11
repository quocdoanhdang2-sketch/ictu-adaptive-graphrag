# Phân Tích Tình Huống Tiêu Biểu (Qualitative Case Studies)

Tài liệu được trích xuất tự động từ `results/checkpoints/` nhằm minh họa định tính ưu thế của **Full Multi-Agent Adaptive GraphRAG** so với `Naive RAG` và `Adaptive GraphRAG (No Verifier)`.

---

## Case Study 1: Tự kiểm chứng & Sửa sai (Self-Correction via Retry Loop)

- **Mã câu hỏi:** `ICTU_QA_147` | **Nhóm:** `cross_reference`
- **Câu hỏi:** Theo Khoản 2 Điều 13 Quyết định số 580/QĐ-ĐHCNTT&TT tham chiếu tới Khoản 1 Điều 13, sinh viên bị buộc thôi học do cảnh báo học tập khi vượt quá giới hạn bao nhiêu lần và có quyền bảo lưu kết quả chuyển sang chương trình thấp hơn theo Khoản 3 không?
- **Ground Truth:** Theo Khoản 1 và Khoản 2 điểm a Điều 13 Quyết định số 580/QĐ-ĐHCNTT&TT, sinh viên bị buộc thôi học khi số lần cảnh báo học tập vượt quá 02 lần liên tiếp hoặc quá 03 lần toàn khóa. Theo Khoản 3 Điều 13, sinh viên thuộc diện bị buộc thôi học theo điểm a, b Khoản 2 được quyền xin xét chuyển sang chương trình đào tạo trình độ thấp hơn hoặc giáo dục thường xuyên tương ứng và được xem xét bảo lưu một phần kết quả học tập đã tích lũy.
- **Chiến lược Router:** `GRAPH_TRAVERSAL` | **Retry:** `1/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.667 | 0.998 | 2.90 |
| Adaptive GraphRAG (No Verifier) | 0.400 | 0.000 | 17.44 |
| **Full System (Ours)** | 0.000 | 0.000 | 90.94 |

### So sánh câu trả lời
- **Naive RAG:** Theo Khoản 2 Điều 13 của Quyết định số 580/QĐ-ĐHCNTT&TT, sinh viên bị buộc thôi học do cảnh báo học tập khi số lần cảnh báo kết quả học tập vượt quá giới hạn quy định tại Khoản 1 Điều này, cụ thể là vượt quá 02 lần liên tiếp hoặc không quá 03 lần trong toàn khóa học. Ngoài ra, theo Khoản 3 Điều 13 của Quyết định này, trường hợp sinh viên thuộc diện bị buộc thôi học theo điểm a, b Khoản 2 sẽ có quyền xin xét chuyển qua các chương trình đào tạo ở trình độ thấp hơn hoặc chương trình giáo dục thường
- **No Verifier:** Theo Khoản 2 Điều 13 Quyết định số 580/QĐ-ĐHCNTT&TT, sinh viên bị buộc thôi học khi số lần cảnh báo học tập vượt quá giới hạn theo quy định tại Khoản 1 Điều 13 (cụ thể là không vượt quá 02 lần liên tiếp hoặc không quá 03 lần trong toàn khóa học). Theo Khoản 3 Điều 13 của Quyết định này, sinh viên thuộc diện bị buộc thôi học theo các điểm a, b khoản 2 có quyền xin xét chuyển qua các chương trình đào tạo ở trình độ thấp hơn hoặc chương trình giáo dục thường xuyên tương ứng và được bảo lưu một phần
- **Full System (Ours):** Theo quy định tại **Quyết định số 580/QĐ-ĐHCNTT&TT**, các vấn đề liên quan đến việc buộc thôi học do cảnh báo học tập và quyền chuyển chương trình đào tạo của sinh viên được quy định cụ thể như sau:

1. **Về giới hạn cảnh báo học tập dẫn đến buộc thôi học:**
   Sinh viên bị buộc thôi học nếu số lần cảnh báo kết quả học tập vượt quá giới hạn quy định, cụ thể là **vượt quá 02 lần liên tiếp hoặc quá 03 lần trong toàn khóa học** [580/QĐ-ĐHCNTT&TT - Điều 13, Khoản 1 & Khoản 2].

2. **Về quyền chuyển chương trình và bảo lưu kết quả:**
   Sinh viên bị buộc thôi học do cảnh báo kết quả học tập hoàn toàn **có quyền** xin xét chuyển qua các chương trình đào tạo ở trình độ thấp hơn hoặc chương trình gi

---

## Case Study 2: Hội thoại Đa lượt & Hồ sơ Người dùng (Multi-turn Context)

- **Mã câu hỏi:** `ICTU_QA_170` | **Nhóm:** `multi_turn_context`
- **Câu hỏi:** Nếu sau khi đăng ký xong mà em thấy quá sức, em được rút bớt học phần đó trong vòng mấy tuần và nếu tự ý bỏ học quá hạn thì bị xử lý thế nào?
- **Ground Truth:** Theo Khoản 4 Điều 10 Quyết định số 580/QĐ-ĐHCNTT&TT, sinh viên chỉ được rút bớt học phần trong 02 tuần kể từ đầu học kỳ chính (01 tuần đầu học kỳ phụ) và không được dưới mức tín chỉ tối thiểu quy định. Ngoài thời hạn này, học phần vẫn giữ nguyên; nếu sinh viên tự ý bỏ học sẽ phải nhận điểm F.
- **Chiến lược Router:** `GRAPH_TRAVERSAL` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.000 | 0.000 | 4.71 |
| Adaptive GraphRAG (No Verifier) | 0.000 | 0.000 | 20.75 |
| **Full System (Ours)** | 0.000 | 0.000 | 14.14 |

### So sánh câu trả lời
- **Naive RAG:** Theo Quy chế đào tạo của trường, thời hạn để sinh viên rút bớt học phần đã đăng ký tùy thuộc vào từng quy chế áp dụng (ví dụ theo Quy chế tín chỉ chung, thời gian này là từ sau 6 tuần đến không quá 8 tuần đối với học kỳ chính, và từ sau 2 tuần đến không quá 4 tuần đối với học kỳ phụ; hoặc theo một số quy định đặc thù/Đại học Thái Nguyên có mốc thời gian khác như từ sau 2 tuần học kỳ chính và không quá 4 tuần). Ngoài thời hạn quy định trên, học phần vẫn được giữ nguyên trong phiếu đăng ký và nếu 
- **No Verifier:** Theo các văn bản quy chế đào tạo áp dụng tại hệ thống của Đại học Thái Nguyên và Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), việc rút bớt học phần đã đăng ký trong học kỳ chính có sự khác biệt tùy theo quyết định cụ thể áp dụng. Theo Quyết định số 135/QĐ-ĐHTN, việc rút bớt học phần chỉ được chấp nhận sau 2 tuần kể từ đầu học kỳ chính và không được muộn quá 4 tuần [135/QĐ-ĐHTN - Điều 11, Khoản 1]. Trong khi đó, theo Quy chế đào tạo theo hệ thống tín chỉ chung, thời hạn này là sau 6
- **Full System (Ours):** Chào bạn, dưới đây là thông tin tổng hợp về quy định rút bớt học phần tại ICTU dựa trên các văn bản quy chế hiện hành:

### 1. Thời hạn rút bớt học phần
Thời hạn rút bớt học phần được quy định khác nhau tùy theo văn bản áp dụng cho từng giai đoạn hoặc đối tượng đào tạo cụ thể:

*   **Theo Quyết định 1117/QĐ-ĐHCNTT&TT:** Việc rút bớt học phần được thực hiện sau 2 tuần kể từ đầu học kỳ chính hoặc sau 1 tuần kể từ đầu học kỳ hè `[Quyết định 1117/QĐ-ĐHCNTT&TT - Điều 10, Khoản 1]`.
*   **Theo Quyết định 135/QĐ-ĐHTN:** Thời hạn rút học phần là từ sau 2 tuần đến không quá 4 tuần đầu học kỳ chính, hoặc sau 1 tuần đến không quá 2 tuần đầu học kỳ hè `[Quyết định 135/QĐ-ĐHTN - Điều 11, Khoản 1]`.
*   *

---

## Case Study 3: Ngoại lệ & Hiệu lực Văn bản (Temporal / Exception Graph Traversal)

- **Mã câu hỏi:** `ICTU_QA_074` | **Nhóm:** `exception_temporal`
- **Câu hỏi:** Ngoài việc cử chuyên gia tham gia giảng dạy và hướng dẫn thực hành, doanh nghiệp có phải thực hiện thêm nghĩa vụ nào khác đối với sinh viên theo học tại doanh nghiệp không?
- **Ground Truth:** Ngoài việc cử chuyên gia giảng dạy và hướng dẫn, doanh nghiệp còn có trách nhiệm phối hợp với nhà trường quản lý sinh viên theo học các học phần tại doanh nghiệp và tổ chức các khóa đào tạo bồi dưỡng, cập nhật kiến thức, kỹ năng cần thiết cho đội ngũ cán bộ của hai bên.
- **Chiến lược Router:** `HYBRID_SEARCH` | **Retry:** `0/2` | **Confidence:** `1.00`

### So sánh định lượng
| Cấu hình | Faithfulness | Answer Correctness | Latency (s) |
|---|---:|---:|---:|
| Naive RAG | 0.083 | 0.338 | 13.79 |
| Adaptive GraphRAG (No Verifier) | 1.000 | 0.488 | 16.53 |
| **Full System (Ours)** | 0.000 | 0.000 | 59.06 |

### So sánh câu trả lời
- **Naive RAG:** Ngoài việc cử chuyên gia tham gia giảng dạy và hướng dẫn thực hành, theo quy định của nhà trường, doanh nghiệp còn phải thực hiện nhiều nghĩa vụ khác đối với sinh viên và nhà trường trong quá trình phối hợp đào tạo. Cụ thể, doanh nghiệp có trách nhiệm chia sẻ cơ sở vật chất, trang thiết bị phần cứng, phần mềm để phục vụ học tập và giảng dạy [1117/QĐ-ĐHCNTT&TT - Điều 3, Khoản 2]; tham gia đánh giá kết quả học tập và thực hiện nhiệm vụ đào tạo theo kế hoạch [1117/QĐ-ĐHCNTT&TT - Điều 3, Khoản 2]; p
- **No Verifier:** Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), ngoài việc cử chuyên gia tham gia giảng dạy và hướng dẫn thực hành, doanh nghiệp còn có nhiều nghĩa vụ quan trọng khác trong quá trình phối hợp đào tạo và tiếp nhận sinh viên thực tập. Cụ thể, doanh nghiệp phải chia sẻ cơ sở vật chất, trang thiết bị phần cứng và phần mềm để phục vụ học tập; phối hợp quản lý sinh viên; tổ chức các khóa đào tạo bồi dưỡng kiến thức cho cán bộ hai bên; cam kết tạo điều kiện tuyển dụng sinh 
- **Full System (Ours):** Chào bạn, với tư cách là Tổng Kiểm Chứng Viên Pháp Lý của ICTU, tôi xin giải đáp thắc mắc của bạn như sau:

Theo quy định của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU), ngoài việc cử chuyên gia tham gia giảng dạy và hướng dẫn thực hành, doanh nghiệp còn có các nghĩa vụ phối hợp quan trọng sau đây:

**1. Đối với công tác đào tạo và phối hợp chung:**
*   **Chia sẻ nguồn lực:** Doanh nghiệp có trách nhiệm chia sẻ cơ sở vật chất, trang thiết bị phần cứng và phần mềm để phục vụ quá trình học tập, giảng dạy nhằm nâng cao kỹ năng thực hành cho sinh viên `[1117/QĐ-ĐHCNTT&TT - Điều 3, Khoản 2, điểm b]`.
*   **Quản lý và bồi dưỡng:** Phối hợp với nhà trường trong việc quản lý sinh viên
