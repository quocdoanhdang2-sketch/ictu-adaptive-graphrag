---
name: vn-legal-parser
description: Phân tích, chuẩn hóa và tách cấu trúc văn bản quy chế tiếng Việt (Chương/Điều/Khoản/Điểm), trích xuất tham chiếu chéo và bảo toàn bảng biểu Markdown cho pipeline ingestion ICTU.
---

# Vietnamese Legal Document Parser (`vn-legal-parser`)

## Mục tiêu
Chuyển đổi văn bản quy chế đào tạo, công tác HSSV, học bổng, kỷ luật của Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) từ Markdown (sinh bởi Docling/Crawl4AI) sang cây cấu trúc phân cấp `VanBan -> Chuong -> Dieu -> Khoan` phục vụ nạp vào Neo4j mà **không cắt chunk mù theo số ký tự**.

## Quy tắc bắt buộc

### 1. Chuẩn hóa văn bản (Unicode & Cleaning)
- Bắt buộc áp dụng `unicodedata.normalize("NFC", text)` cho toàn bộ nội dung trước khi chạy bất kỳ regex nào.
- Xóa các dòng header/footer lặp lại theo trang (số trang, tên trường lặp lại giữa trang PDF), giữ nguyên xuống dòng có nghĩa và cấu trúc bảng Markdown.

### 2. Regex tách phân cấp Chương / Điều / Khoản / Điểm
Sử dụng bộ regex chuẩn (cờ `re.MULTILINE | re.UNICODE`) để nhận diện ranh giới pháp lý:

- **Chương**:
  ```python
  CHUONG_RE = re.compile(
      r"^(?:#{1,4}\s*)?(?:\*{1,2})?CHƯƠNG\s+([IVXLCDM]+|\d+)(?:\s*[:.\-–]?\s*(.*))?(?:\*{1,2})?$",
      re.MULTILINE | re.IGNORECASE | re.UNICODE,
  )
  ```
- **Điều**:
  ```python
  DIEU_RE = re.compile(
      r"^(?:#{1,4}\s*)?(?:\*{1,2})?Điều\s+(\d+[a-zA-Z]?)\s*[\.:–\-]\s*(.+?)(?:\*{1,2})?$",
      re.MULTILINE | re.UNICODE,
  )
  ```
- **Khoản** (đánh số đầu dòng `1.`, `2.`, tránh bắt nhầm số thứ tự trong bảng):
  ```python
  KHOAN_RE = re.compile(
      r"^(?!\|)\s*(\d+)\.\s+(.+)$",
      re.MULTILINE | re.UNICODE,
  )
  ```
- **Điểm** (`a)`, `b)`, `đ)`):
  ```python
  DIEM_RE = re.compile(
      r"^(?!\|)\s*([a-zđ])\)\s+(.+)$",
      re.MULTILINE | re.UNICODE,
  )
  ```
- Nếu một `Điều` không chia `Khoản` tường minh, tạo mặc định một node `Khoan` số `0` chứa toàn bộ thân `Điều`.
- Các `Điểm` (`a)`, `b)`, `đ)`) được giữ gắn liền trong `Khoan` cha tương ứng (và lưu metadata danh sách điểm nếu cần) để không bị mất ngữ cảnh câu dẫn của Khoản.

### 3. Bắt tham chiếu chéo tiếng Việt (Cross-Reference Extraction)
Trích xuất đầy đủ các liên kết nội bộ và liên văn bản để dựng cạnh `THAM_CHIEU` và `SUA_DOI_BO_SUNG`:
- Tham chiếu nội bộ / liên điều khoản:
  ```python
  CROSS_REF_RE = re.compile(
      r"(?:điểm\s+([a-zđ])\s+)?(?:khoản\s+(\d+)\s+)?Điều\s+(\d+[a-zA-Z]?)"
      r"(?:\s+(?:của\s+)?(?:Quy\s+(?:chế|định)|Quyết\s+định|Thông\s+tư)\s+(?:này|số\s+([\w/\-]+)))?",
      re.IGNORECASE | re.UNICODE,
  )
  ```
- Tham chiếu sửa đổi / bổ sung / thay thế / bãi bỏ:
  ```python
  AMENDMENT_RE = re.compile(
      r"(sửa\s+đổi|bổ\s+sung|thay\s+thế|bãi\s+bỏ).{0,80}?(?:Quyết\s+định|Quy\s+định|Quy\s+chế)\s+số\s+([\w/\-]+)",
      re.IGNORECASE | re.UNICODE,
  )
  ```

### 4. Bảo toàn bảng biểu Markdown (Markdown Table Preservation)
- Trước khi tách `Khoan`, nhận diện các khối bảng Markdown liên tiếp (dòng bắt đầu bằng `|` kèm dòng phân cách `|---|`).
- **Tuyệt đối không** cắt giữa bảng biểu. Gắn nguyên khối bảng (gồm đầy đủ header + separator + toàn bộ hàng dữ liệu) vào `Khoan` hoặc `Dieu` chứa nó.
- Nếu bảng quá dài (> 2500 ký tự), chỉ được chia theo nhóm hàng **kèm lặp lại dòng header + separator** cho mỗi phần con và đánh dấu `table_part_index`.

## Đầu ra mong đợi
Mỗi văn bản sau khi parse trả về đối tượng Pydantic chuẩn hóa gồm:
- `doc_id`, `so_hieu`, `title`, `category`, `source_url`, `effective_date`, `status`
- Cây phân cấp `chapters` → `articles` → `clauses` (mỗi node có `node_id` định danh duy nhất, ví dụ `QD123_D15_K2`)
- Danh sách `cross_references` và `amendments` đã chuẩn hóa để nạp trực tiếp vào Neo4j.
