## Mô tả thay đổi (Summary)
- [ ] Mô tả ngắn gọn mục tiêu của PR và các tệp chính thay đổi.

## Danh mục kiểm tra chất lượng (Quality Gates)
- [ ] `uv run ruff check src/ tests/` — 0 lỗi lint / format.
- [ ] `uv run mypy src/` — 0 lỗi kiểu dữ liệu.
- [ ] `uv run bandit -r src/ -ll` — 0 cảnh báo bảo mật mức Medium/High.
- [ ] `uv run pytest -v` — 100% unit tests & adversarial tests đạt.
- [ ] `uv run python -m src.harness.agent_harness` — 6/6 bất biến Agent Harness đạt.
- [ ] Xác nhận **không** commit `.env`, API keys, mật khẩu, hoặc tệp dump `backups/*.dump`.

## Kiểm duyệt & Gộp code (Flexible Workflow)
- [ ] Đã tự rà soát (self-review) hoặc trao đổi cùng thành viên còn lại (`@quocdoanhdang2-sketch` / `@dtc245160017-arch`) trước khi merge vào `main`.
