# Nhóm Tác Giả & Phân Công Phát Triển

Dự án **ICTU Adaptive GraphRAG** được nghiên cứu và phát triển bởi 2 sinh viên lớp **Khoa học máy tính K23A** — **Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU, Đại học Thái Nguyên)**. Cả hai thành viên đều có quyền **Write** trên repository, cùng lên ý tưởng, viết code, tự kiểm tra và gộp code linh hoạt.

| Thành viên | GitHub | Quyền Repo | Lớp / Đơn vị | Phạm vi phụ trách chính |
|---|---|---|---|---|
| **Đặng Quốc Doanh** | [@quocdoanhdang2-sketch](https://github.com/quocdoanhdang2-sketch) | Write (Owner) | KHMT K23A — ICTU | Kiến trúc hệ thống, Crawler / OCR / KG Builder 3 pha, LangGraph Multi-Agent, FastAPI & Chainlit UI |
| **Ngô Quang Minh** | [@dtc245160017-arch](https://github.com/dtc245160017-arch) | Write (Collaborator) | KHMT K23A — ICTU | Kiểm toán đồ thị (KG Audit), đối chiếu ngưỡng quy chế ICTU, bộ Benchmark Gold & Cohen's Kappa, Agent Harness, huấn luyện Local Adaptive Router |

## Nguyên tắc cộng tác linh hoạt
- Cả **Đặng Quốc Doanh** (`@quocdoanhdang2-sketch`) và **Ngô Quang Minh** (`@dtc245160017-arch`) đều có quyền **Write**, tự do phát triển trên nhánh tính năng hoặc trực tiếp trên `main`, tự rà soát (self-review) và tự gộp (self-merge) mà không bị khóa duyệt bắt buộc.
- Trước khi push/merge vào `main`, khuyến nghị chạy `.\scripts\run_all_gates.ps1` để đảm bảo 4 cổng chất lượng (`ruff check`, `mypy src/`, `bandit -r src/ -ll`, và `pytest -v` + `agent_harness`) đều xanh 100%.
- Bộ dữ liệu kiểm chuẩn `data/eval_dataset/ictu_qa_gold.jsonl` được hỗ trợ chấm độc lập và kiểm định độ đồng thuận liên người chấm bằng chỉ số **Cohen's Kappa** (`src/evaluation/human_review.py`).
