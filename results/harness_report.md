# Báo Cáo Kiểm Chứng Agent Harness (6 Bất Biến Hệ Thống)

- **Chế độ chạy:** `offline_mocked`
- **Kết quả tổng hợp:** `6/6` (PASS)
- **Thời điểm:** `2026-12-11T09:53:58.318022+00:00`

| Mã | Bất biến (Invariant) | Trạng thái | Chi tiết kiểm chứng |
|---|---|---|---|
| `INV-1` | Router Trajectory | **PASS** | All 4 routing strategies matched expected trajectories. |
| `INV-2` | Tool Contract | **PASS** | hybrid_chunks=1, expanded=1, semantic_edges=1, calc_warned=True |
| `INV-3` | Bounded Retry Loop (<= 2) | **PASS** | retry_count=2, max_retries=2, retriever_calls=3 |
| `INV-4` | Citation Grounding Integrity | **PASS** | grounded_verdict=SUPPORTED, fabricated_verdict=MISSING_EVIDENCE |
| `INV-5` | Cypher Prompt Injection Guard | **PASS** | Blocked 8/8 adversarial Cypher payloads. |
| `INV-6` | Telemetry Completeness | **PASS** | missing=[], trace_steps=4, nodes_timed=['router', 'retriever', 'hypothesis', 'verifier'] |
