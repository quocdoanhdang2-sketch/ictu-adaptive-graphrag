# Báo Cáo Kiểm Toán Chất Lượng Đồ Thị Tri Thức ICTU (Neo4j 5.x)

- **Thời điểm kiểm toán (UTC):** `2026-11-27T08:49:11.949813+00:00`
- **Tổng số nút (Nodes):** `1812` (trong đó `:SemanticEntity` = `75`)
- **Tổng số cạnh (Edges):** `1937`

---

## 1. Thống kê Nút theo Ontology Label

### 1.1. Structural Nodes
| Label | Số lượng |
|---|---:|
| `:VanBan` | 23 |
| `:Chuong` | 54 |
| `:Dieu` | 377 |
| `:Khoan` | 1283 |

### 1.2. Semantic Nodes
| Label | Số lượng |
|---|---:|
| `:DoiTuong` | 28 |
| `:DieuKien` | 19 |
| `:QuyenLoi_NghiaVu` | 28 |
| `:CheTai` | 0 |
| `:NgoaiLe` | 0 |

## 2. Thống kê Cạnh theo Ontology Relationship Type

| Relationship Type | Số lượng |
|---|---:|
| `[:CHUA]` | 1749 |
| `[:THAM_CHIEU]` | 107 |
| `[:SUA_DOI_BO_SUNG]` | 0 |
| `[:AP_DUNG_CHO]` | 33 |
| `[:YEU_CAU_DIEU_KIEN]` | 20 |
| `[:DAN_DEN_KET_QUA]` | 28 |
| `[:CO_NGOAI_LE]` | 0 |

## 3. Kiểm tra Toàn vẹn & Phát hiện Lỗi Dữ liệu

| Hạng mục kiểm tra | Kết quả | Trạng thái |
|---|---:|---|
| Số `Khoan` thiếu embedding | 0 | PASS |
| Số `VanBan` không có `Khoan` | 0 | PASS |
| Tổng `cross_references` trong `chunks.jsonl` | 141 | INFO |
| `cross_references` nối đích thành công | 123 | INFO |
| `cross_references` treo (dangling references) | 18 | NEEDS_REVIEW |

### Danh sách Dangling Cross-References
| Nguồn (`node_id`) | Tham chiếu gốc (`raw_text`) | Đích dự kiến | Lý do |
|---|---|---|---|
| `ICTU_08_2016_TT_BGD_T_66d37b_D2_K1` | theo khoản 2 Điều 24 | Điều 24, Khoản 2 | Không tìm thấy nút đích 'ICTU_08_2016_TT_BGD_T_66d37b_D24_K2' (hoặc 'ICTU_08_2016_TT_BGD_T_66d37b_D24') trong cùng văn bản |
| `ICTU_08_2016_TT_BGD_T_66d37b_D3_K4` | quy định tại khoản 2 Điều 24 | Điều 24, Khoản 2 | Không tìm thấy nút đích 'ICTU_08_2016_TT_BGD_T_66d37b_D24_K2' (hoặc 'ICTU_08_2016_TT_BGD_T_66d37b_D24') trong cùng văn bản |
| `ICTU_08_2016_TT_BGD_T_66d37b_D5_K2` | Điểm a khoản 1 Điều 5 Thông tư số 48/2011/TT-BGDĐT | 48/2011/TT-BGDĐT | Không tìm thấy VanBan.so_hieu khớp '48/2011/TT-BGDĐT' trên Neo4j |
| `ICTU_08_2016_TT_BGD_T_66d37b_D5_K2` | Khoản 1 Điều 9 Thông tư số 28/2009/TT-BGDĐT | 28/2009/TT-BGDĐT | Không tìm thấy VanBan.so_hieu khớp '28/2009/TT-BGDĐT' trên Neo4j |
| `ICTU_08_2016_TT_BGD_T_66d37b_D5_K2` | Khoản 1 Điều 10 Quyết định số 18/2007/QĐ-BGDĐT | 18/2007/QĐ-BGDĐT | Không tìm thấy VanBan.so_hieu khớp '18/2007/QĐ-BGDĐT' trên Neo4j |
| `ICTU_08_2016_TT_BGD_T_66d37b_D5_K2` | Điều 6 Thông tư số 47/2014/TT-BGDĐT | 47/2014/TT-BGDĐT | Không tìm thấy VanBan.so_hieu khớp '47/2014/TT-BGDĐT' trên Neo4j |
| `ICTU_1121_1997_Q_TTg_0da624_D0_K0` | theo Điều 66 | Điều 66 | Không tìm thấy nút đích 'ICTU_1121_1997_Q_TTg_0da624_D66' (hoặc 'ICTU_1121_1997_Q_TTg_0da624_D66') trong cùng văn bản |
| `ICTU_1121_1997_Q_TTg_0da624_D0_K0` | Điều 1 | Điều 1 | Không tìm thấy nút đích 'ICTU_1121_1997_Q_TTg_0da624_D1' (hoặc 'ICTU_1121_1997_Q_TTg_0da624_D1') trong cùng văn bản |
| `ICTU_1121_1997_Q_TTg_0da624_D0_K0` | Điều 2 | Điều 2 | Không tìm thấy nút đích 'ICTU_1121_1997_Q_TTg_0da624_D2' (hoặc 'ICTU_1121_1997_Q_TTg_0da624_D2') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_c4be80_D9_K3` | Điều 10 | Điều 10 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_c4be80_D10' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_c4be80_D10') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_c5f3c3_D6_K1` | quy định tại Điều 12 của Quy định này | Điều 12 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_c5f3c3_D12' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_c5f3c3_D12') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_ea37ca_D3_K0` | điều 3 | Điều 3 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_ea37ca_D3' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_ea37ca_D3') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_ecab8b_D4_K5` | quy định tại điểm a khoản 4 Điều 12 | Điều 12, Khoản 4 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D12_K4' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D12') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_ecab8b_D4_K5` | Điều 13 của Quy chế này | Điều 13 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D13' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D13') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_ecab8b_D12_K3` | quy định tại khoản 5 Điều 4 của Quy chế này | Điều 4, Khoản 5 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D4_K5' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D4') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_ecab8b_D12_K3` | quy định tại khoản 2 Điều 23 của Quy chế này | Điều 23, Khoản 2 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D23_K2' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D23') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_ecab8b_D12_K5` | quy định tại khoản 5 Điều 4 của Quy chế này | Điều 4, Khoản 5 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D4_K5' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D4') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_ecab8b_D21_K2` | quy định tại khoản 3 Điều 11 của Quy chế này | Điều 11, Khoản 3 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D11_K3' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_ecab8b_D11') trong cùng văn bản |

## 4. Top 15 Nút có Bậc Kết nối Cao nhất (Hub Nodes)

| # | Node ID | Labels | Tiêu đề / Tên | In | Out | Tổng bậc |
|---:|---|---|---|---:|---:|---:|
| 1 | `ICTU_135_Q_HTN_2bad11` | `:VanBan` | Trích Quyết định số 135/QĐ-ĐHTN về việc ban hành “quy định đào... | 0 | 30 | **30** |
| 2 | `ICTU_DAO_TAO_PHAP_QUY_4e75ab` | `:VanBan` | Quyết định Ban hành Quy chế tuyển sinh đại học và cao đẳng hìn... | 0 | 29 | **29** |
| 3 | `ICTU_25_2006_Q_BGD_T_4c02b0` | `:VanBan` | Trích Quyết định số 25/2006/QĐ-BGDĐT: Quy chế đào tạo đại học ... | 0 | 19 | **19** |
| 4 | `ICTU_DAO_TAO_PHAP_QUY_94ac7d_CII` | `:Chuong` | ## TUYỂN SINH | 1 | 15 | **16** |
| 5 | `ICTU_1117_Q_HCNTT_TT_a74e17_CII` | `:Chuong` | ### TUYỂN SINH VÀ TỔ CHỨC ĐÀO TẠO | 1 | 14 | **15** |
| 6 | `ICTU_1468_Q_HCNTT_TT_c338ff_D6` | `:Dieu` | Nhiệm vụ của chủ nhiệm lớp | 1 | 14 | **15** |
| 7 | `ICTU_1010_Q_4da147_D3` | `:Dieu` | Thuật ngữ và khái niệm | 2 | 13 | **15** |
| 8 | `ICTU_DAO_TAO_PHAP_QUY_103864_CII` | `:Chuong` | TỔ CHỨC ĐÀO TẠO | 1 | 13 | **14** |
| 9 | `ICTU_1468_Q_HCNTT_TT_c338ff_D5` | `:Dieu` | Nhiệm vụ chung của chủ nhiệm lớp và hỗ trợ sinh viên | 1 | 13 | **14** |
| 10 | `ICTU_DAO_TAO_PHAP_QUY_c8c95a_CII` | `:Chuong` | TỔ CHỨC ĐÀO TẠO | 1 | 13 | **14** |
| 11 | `ICTU_1468_Q_HCNTT_TT_c338ff_D8` | `:Dieu` | Quyền hạn của chủ nhiệm lớp và hỗ trợ sinh viên | 1 | 12 | **13** |
| 12 | `ICTU_113_Q_HCNTT_TT_735403` | `:VanBan` | Xem tại đây | 0 | 12 | **12** |
| 13 | `ICTU_10_2016_TT_BGD_T_810db6_D4` | `:Dieu` | Nhiệm vụ của sinh viên | 1 | 11 | **12** |
| 14 | `ICTU_1117_Q_HCNTT_TT_a74e17_D3_K1` | `:Khoan` | [QĐ số 1117/QĐ-ĐHCNTT&TT V/v ban hành Quy định đào tạo trình đ... | 1 | 11 | **12** |
| 15 | `ICTU_DAO_TAO_PHAP_QUY_94ac7d_CIV` | `:Chuong` | HOẠT ĐỘNG ĐÀO TẠO | 1 | 11 | **12** |

## 5. Trạng thái Chỉ mục Neo4j (Vector / Full-Text / Constraints)

| Index Name | Type | State | Labels | Properties |
|---|---|---|---|---|
| `chuong_node_id_unique` | `RANGE` | `ONLINE` | Chuong | node_id |
| `dieu_node_id_unique` | `RANGE` | `ONLINE` | Dieu | node_id |
| `index_343aff4e` | `LOOKUP` | `ONLINE` | - | - |
| `index_f7700477` | `LOOKUP` | `ONLINE` | - | - |
| `khoan_fulltext_index` | `FULLTEXT` | `ONLINE` | Khoan | content, breadcrumb |
| `khoan_node_id_unique` | `RANGE` | `ONLINE` | Khoan | node_id |
| `khoan_vector_index` | `VECTOR` | `ONLINE` | Khoan | embedding |
| `semantic_entity_id_unique` | `RANGE` | `ONLINE` | SemanticEntity | entity_id |
| `vanban_doc_id_unique` | `RANGE` | `ONLINE` | VanBan | doc_id |
