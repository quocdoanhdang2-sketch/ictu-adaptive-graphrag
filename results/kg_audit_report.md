# Báo Cáo Kiểm Toán Chất Lượng Đồ Thị Tri Thức ICTU (Neo4j 5.x)

- **Thời điểm kiểm toán (UTC):** `2026-12-13T18:46:13.074001+00:00`
- **Tổng số nút (Nodes):** `4376` (trong đó `:SemanticEntity` = `977`)
- **Tổng số cạnh (Edges):** `5018`

---

## 1. Thống kê Nút theo Ontology Label

### 1.1. Structural Nodes
| Label | Số lượng |
|---|---:|
| `:VanBan` | 77 |
| `:Chuong` | 133 |
| `:Dieu` | 758 |
| `:Khoan` | 2431 |

### 1.2. Semantic Nodes
| Label | Số lượng |
|---|---:|
| `:DoiTuong` | 184 |
| `:DieuKien` | 313 |
| `:QuyenLoi_NghiaVu` | 392 |
| `:CheTai` | 50 |
| `:NgoaiLe` | 38 |

## 2. Thống kê Cạnh theo Ontology Relationship Type

| Relationship Type | Số lượng |
|---|---:|
| `[:CHUA]` | 3403 |
| `[:THAM_CHIEU]` | 186 |
| `[:SUA_DOI_BO_SUNG]` | 33 |
| `[:AP_DUNG_CHO]` | 486 |
| `[:YEU_CAU_DIEU_KIEN]` | 362 |
| `[:DAN_DEN_KET_QUA]` | 508 |
| `[:CO_NGOAI_LE]` | 40 |

## 3. Kiểm tra Toàn vẹn & Phát hiện Lỗi Dữ liệu

| Hạng mục kiểm tra | Kết quả | Trạng thái |
|---|---:|---|
| Số `Khoan` thiếu embedding | 0 | PASS |
| Số `VanBan` không có `Khoan` (bỏ qua stub) | 0 | PASS |
| Số `VanBan` dạng stub (`is_stub=true`, QĐ cũ bị thay thế/bãi bỏ) | 25 | INFO |
| Tổng `cross_references` trong `chunks.jsonl` | 245 | INFO |
| `cross_references` nối đích thành công | 221 | INFO |
| `cross_references` treo (dangling references) | 24 | NEEDS_REVIEW |

### Danh sách Dangling Cross-References
| Nguồn (`node_id`) | Tham chiếu gốc (`raw_text`) | Đích dự kiến | Lý do |
|---|---|---|---|
| `ICTU_08_2016_TT_BGD_T_66d37b_D2_K1` | theo khoản 2 Điều 24 | Điều 24, Khoản 2 | Không tìm thấy nút đích 'ICTU_08_2016_TT_BGD_T_66d37b_D24_K2' (hoặc 'ICTU_08_2016_TT_BGD_T_66d37b_D24') trong cùng văn bản |
| `ICTU_08_2016_TT_BGD_T_66d37b_D3_K4` | quy định tại khoản 2 Điều 24 | Điều 24, Khoản 2 | Không tìm thấy nút đích 'ICTU_08_2016_TT_BGD_T_66d37b_D24_K2' (hoặc 'ICTU_08_2016_TT_BGD_T_66d37b_D24') trong cùng văn bản |
| `ICTU_08_2016_TT_BGD_T_66d37b_D5_K2` | Điểm a khoản 1 Điều 5 Thông tư số 48/2011/TT-BGDĐT | 48/2011/TT-BGDĐT | Không tìm thấy VanBan.so_hieu hoặc VanBan.title khớp '48/2011/TT-BGDĐT' trên Neo4j |
| `ICTU_08_2016_TT_BGD_T_66d37b_D5_K2` | Khoản 1 Điều 9 Thông tư số 28/2009/TT-BGDĐT | 28/2009/TT-BGDĐT | Không tìm thấy VanBan.so_hieu hoặc VanBan.title khớp '28/2009/TT-BGDĐT' trên Neo4j |
| `ICTU_08_2016_TT_BGD_T_66d37b_D5_K2` | Khoản 1 Điều 10 Quyết định số 18/2007/QĐ-BGDĐT | 18/2007/QĐ-BGDĐT | Không tìm thấy VanBan.so_hieu hoặc VanBan.title khớp '18/2007/QĐ-BGDĐT' trên Neo4j |
| `ICTU_1121_1997_Q_TTg_0da624_D0_K0` | theo Điều 66 | Điều 66 | Không tìm thấy nút đích 'ICTU_1121_1997_Q_TTg_0da624_D66' (hoặc 'ICTU_1121_1997_Q_TTg_0da624_D66') trong cùng văn bản |
| `ICTU_1121_1997_Q_TTg_0da624_D0_K0` | Điều 1 | Điều 1 | Không tìm thấy nút đích 'ICTU_1121_1997_Q_TTg_0da624_D1' (hoặc 'ICTU_1121_1997_Q_TTg_0da624_D1') trong cùng văn bản |
| `ICTU_1121_1997_Q_TTg_0da624_D0_K0` | Điều 2 | Điều 2 | Không tìm thấy nút đích 'ICTU_1121_1997_Q_TTg_0da624_D2' (hoặc 'ICTU_1121_1997_Q_TTg_0da624_D2') trong cùng văn bản |
| `ICTU_21_2019_TT_BGD_T_2cbd3e_D2_K2` | quy định tại Điều 18 của Quy chế này | Điều 18 | Không tìm thấy nút đích 'ICTU_21_2019_TT_BGD_T_2cbd3e_D18' (hoặc 'ICTU_21_2019_TT_BGD_T_2cbd3e_D18') trong cùng văn bản |
| `ICTU_21_2019_TT_BGD_T_2cbd3e_D5_K2` | quy định tại Điều 25 của Quy chế này | Điều 25 | Không tìm thấy nút đích 'ICTU_21_2019_TT_BGD_T_2cbd3e_D25' (hoặc 'ICTU_21_2019_TT_BGD_T_2cbd3e_D25') trong cùng văn bản |
| `ICTU_21_2019_TT_BGD_T_2cbd3e_D5_K2` | Điều 22 | Điều 22 | Không tìm thấy nút đích 'ICTU_21_2019_TT_BGD_T_2cbd3e_D22' (hoặc 'ICTU_21_2019_TT_BGD_T_2cbd3e_D22') trong cùng văn bản |
| `ICTU_21_2019_TT_BGD_T_2cbd3e_D5_K2` | Điều 23 | Điều 23 | Không tìm thấy nút đích 'ICTU_21_2019_TT_BGD_T_2cbd3e_D23' (hoặc 'ICTU_21_2019_TT_BGD_T_2cbd3e_D23') trong cùng văn bản |
| `ICTU_21_2019_TT_BGD_T_2cbd3e_D5_K2` | Điều 24 của Quy chế này | Điều 24 | Không tìm thấy nút đích 'ICTU_21_2019_TT_BGD_T_2cbd3e_D24' (hoặc 'ICTU_21_2019_TT_BGD_T_2cbd3e_D24') trong cùng văn bản |
| `ICTU_21_2019_TT_BGD_T_2cbd3e_D5_K2` | quy định tại Điều 18 của Quy chế này | Điều 18 | Không tìm thấy nút đích 'ICTU_21_2019_TT_BGD_T_2cbd3e_D18' (hoặc 'ICTU_21_2019_TT_BGD_T_2cbd3e_D18') trong cùng văn bản |
| `ICTU_238_2025_N_CP_3cdc96_D6_K2` | Điều 9 | Điều 9 | Không tìm thấy nút đích 'ICTU_238_2025_N_CP_3cdc96_D9' (hoặc 'ICTU_238_2025_N_CP_3cdc96_D9') trong cùng văn bản |
| `ICTU_238_2025_N_CP_3cdc96_D18_K5` | khoản 11 Điều 15 | Điều 15, Khoản 11 | Không tìm thấy nút đích 'ICTU_238_2025_N_CP_3cdc96_D15_K11' (hoặc 'ICTU_238_2025_N_CP_3cdc96_D15') trong cùng văn bản |
| `ICTU_472_Q_1814eb_D10_K0` | quy định tại Điều 11 của Quy định này | Điều 11 | Không tìm thấy nút đích 'ICTU_472_Q_1814eb_D11' (hoặc 'ICTU_472_Q_1814eb_D11') trong cùng văn bản |
| `ICTU_472_Q_1814eb_D19_K1` | quy định tại khoản 3 điều 13 của Quy định này | Điều 13, Khoản 3 | Không tìm thấy nút đích 'ICTU_472_Q_1814eb_D13_K3' (hoặc 'ICTU_472_Q_1814eb_D13') trong cùng văn bản |
| `ICTU_472_Q_1814eb_D31_K1` | theo Điều 14 | Điều 14 | Không tìm thấy nút đích 'ICTU_472_Q_1814eb_D14' (hoặc 'ICTU_472_Q_1814eb_D14') trong cùng văn bản |
| `ICTU_472_Q_1814eb_D32_K1` | điều 5 | Điều 5 | Không tìm thấy nút đích 'ICTU_472_Q_1814eb_D5' (hoặc 'ICTU_472_Q_1814eb_D5') trong cùng văn bản |
| `ICTU_472_Q_1814eb_D32_K1` | quy định tại khoản 3 Điều 27 của Quy định này | Điều 27, Khoản 3 | Không tìm thấy nút đích 'ICTU_472_Q_1814eb_D27_K3' (hoặc 'ICTU_472_Q_1814eb_D27') trong cùng văn bản |
| `ICTU_520_Q_HCNTT_TT_ba4054_D1_K1` | Điều 14 | Điều 14 | Không tìm thấy nút đích 'ICTU_520_Q_HCNTT_TT_ba4054_D14' (hoặc 'ICTU_520_Q_HCNTT_TT_ba4054_D14') trong cùng văn bản |
| `ICTU_580_Q_HCNTT_TT_7589ee_D22_K4` | quy định tại khoản 1 Điều 19 của Quy định này | Điều 19, Khoản 1 | Không tìm thấy nút đích 'ICTU_580_Q_HCNTT_TT_7589ee_D19_K1' (hoặc 'ICTU_580_Q_HCNTT_TT_7589ee_D19') trong cùng văn bản |
| `ICTU_DAO_TAO_PHAP_QUY_c4be80_D9_K3` | Điều 10 | Điều 10 | Không tìm thấy nút đích 'ICTU_DAO_TAO_PHAP_QUY_c4be80_D10' (hoặc 'ICTU_DAO_TAO_PHAP_QUY_c4be80_D10') trong cùng văn bản |

## 4. Top 15 Nút có Bậc Kết nối Cao nhất (Hub Nodes)

| # | Node ID | Labels | Tiêu đề / Tên | In | Out | Tổng bậc |
|---:|---|---|---|---:|---:|---:|
| 1 | `SEM_DOITUONG_9ea2b18ba2` | `:DoiTuong` | Sinh viên | 121 | 0 | **121** |
| 2 | `SEM_DOITUONG_42fabb3447` | `:DoiTuong` | Người học | 53 | 0 | **53** |
| 3 | `ICTU_DAO_TAO_PHAP_QUY_4e75ab` | `:VanBan` | Quyết định Ban hành Quy chế tuyển sinh đại học và cao đẳng hìn... | 0 | 31 | **31** |
| 4 | `ICTU_135_Q_HTN_2bad11` | `:VanBan` | Trích Quyết định số 135/QĐ-ĐHTN về việc ban hành “quy định đào... | 0 | 30 | **30** |
| 5 | `ICTU_679_Q_HCNTT_TT_5c49cf_D3` | `:Dieu` | Thủ trưởng các đơn vị và các cá nhân có liên quan chịu trách n... | 1 | 20 | **21** |
| 6 | `ICTU_25_2006_Q_BGD_T_4c02b0` | `:VanBan` | Trích Quyết định số 25/2006/QĐ-BGDĐT: Quy chế đào tạo đại học ... | 0 | 19 | **19** |
| 7 | `ICTU_488_Q_HCNTT_TT_b827c3_CI` | `:Chuong` | ### QUY ĐỊNH CHUNG | 1 | 18 | **19** |
| 8 | `ICTU_DAO_TAO_NOI_BO_521bdb` | `:VanBan` | Quy định đào tạo hình thức VLVH trình độ đại học | 0 | 17 | **17** |
| 9 | `ICTU_989_Q_HCNTT_TT_899467_D5` | `:Dieu` | Hồ sơ theo dõi quá trình học tập, rèn luyện | 5 | 12 | **17** |
| 10 | `SEM_DOITUONG_11c6c88a46` | `:DoiTuong` | Giảng viên | 17 | 0 | **17** |
| 11 | `ICTU_DAO_TAO_PHAP_QUY_94ac7d_CII` | `:Chuong` | ## TUYỂN SINH | 1 | 15 | **16** |
| 12 | `ICTU_1117_Q_HCNTT_TT_a74e17_CII` | `:Chuong` | ### TUYỂN SINH VÀ TỔ CHỨC ĐÀO TẠO | 1 | 14 | **15** |
| 13 | `ICTU_1468_Q_HCNTT_TT_c338ff_D6` | `:Dieu` | Nhiệm vụ của chủ nhiệm lớp | 1 | 14 | **15** |
| 14 | `ICTU_256_Q_HCNTT_TT_976a7a_D5` | `:Dieu` | Quyền của người học | 1 | 14 | **15** |
| 15 | `ICTU_238_2025_N_CP_3cdc96_D10` | `:Dieu` | Học phí đối với giáo dục đại học | 2 | 13 | **15** |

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
