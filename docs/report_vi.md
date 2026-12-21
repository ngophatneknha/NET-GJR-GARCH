# Ghi chú kết quả thực nghiệm: DS-NET-GARCH-OVX và so sánh với 14 mô hình (1986–2023)

Tài liệu này tổng hợp lại toàn bộ kết quả chạy trên 4 mặt hàng năng lượng (**WTI, Brent, Heating Oil, Jet Fuel**), lấy dữ liệu hàng ngày từ 2007 đến 2026 (kiểm tra ngoài mẫu 12 năm 2015–2026, khoảng 2.925 phiên). Phần dưới tách riêng những mô hình lấy từ các bài báo trước và phần công thức do mình tự chỉnh sửa.

---

## 1. Phần của bài báo cũ và phần mình tự chỉnh sửa

Các mô hình đối chứng lấy từ nghiên cứu trước gồm:
- Nhóm cổ điển (1986–2009): `Rolling-250`, `GARCH(1,1)-t` (Bollerslev, 1986), `EGARCH(1,1)-t` (Nelson, 1991), `GJR-GARCH(1,1)-t` (Glosten và cộng sự, 1993), `EWMA` (RiskMetrics, 1996), và `HAR-QLIKE` (Corsi, 2009).
- Nhóm hiện đại hơn (2015–2023): `SHAR` tách biến động tốt/xấu (Patton & Sheppard, 2015), `GARCH-NN` dùng mạng nơ-ron PyTorch (Kim & Won, 2018; Bucci, 2020), và `XGB-HAR` dùng XGBoost tối ưu trực tiếp QLIKE (Christensen và cộng sự, 2023).
- Đối chứng công bằng có OVX: `GJR-OVX` là bản `GJR-GARCH (1993)` gốc nhưng được cấp cùng chuỗi OVX như mô hình của mình, để xem phần thắng đến từ dữ liệu OVX hay từ công thức mới.

Công thức mình xây dựng là **`DS-NET-GARCH-OVX`**, sửa trực tiếp từ `GJR-GARCH (1993)` ở ba chỗ:

$$h_{i,t} = \omega_i + \left(\alpha_i + \frac{\gamma_i}{1 + \exp(1{,}5\, z_{i,t-1})}\right)\frac{r_{i,t-1}^2}{1 + \kappa_i z_{i,t-1}^2} + \Big[\beta_i + \delta_i^- \, \mathbb{I}_{R_{i,t-1}^{\text{net}}<0}\, M_{i,t-1}\Big]\, h_{i,t-1} + \theta_i \, V_{t-1}^{\text{OVX}}$$

1. Thay $r_{i,t-1}^2$ bằng cú sốc giảm chấn $r_{i,t-1}^2 / (1 + \kappa_i z_{i,t-1}^2)$ để phương sai không bị vọt quá đà sau những phiên sập mạnh như năm 2020.
2. Thay bước nhảy cứng $\mathbb{I}_{r_{i,t-1}<0}$ bằng hàm sigmoid mượt theo $z_{i,t-1}$.
3. Cộng thêm lan truyền từ 5 mặt hàng năng lượng còn lại khi cả rổ cùng giảm ($R_{i,t-1}^{\text{net}} < 0$), cùng phương sai ngầm định ngày từ chỉ số quyền chọn dầu CBOE OVX: $V_{t-1}^{\text{OVX}} = (\text{OVX}_{t-1}/100)^2 / 252$. Toàn bộ biến đầu vào đều lấy từ ngày $t-1$ trở về trước.

---

## 2. Kết quả gộp 4 mặt hàng (2015–2026)

| Mô hình | Nhóm | QLIKE 1 ngày ↓ | QLIKE 5 ngày ↓ | QLIKE 21 ngày ↓ | 21 ngày (bỏ 2020) ↓ | MAE 21 ngày ↓ | MCS $p$ (21 ngày) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| Rolling-250 | Cơ bản | 1,9218 | 0,7075 | 0,5479 | 0,3598 | 1,03% | 0,022 |
| EWMA (1996) | Cổ điển | 1,6528 | 0,4698 | 0,4099 | 0,2921 | 0,81% | 0,064 |
| GARCH(1,1)-t (1986) | Cổ điển | 1,6366 | 0,4503 | 0,3688 | 0,2581 | 0,77% | 0,200 |
| EGARCH(1,1)-t (1991) | Cổ điển | 1,6398 | 0,4479 | 0,3468 | 0,2672 | 0,71% | 0,254 |
| GJR-GARCH (1993) | Bản gốc | 1,6417 | 0,4555 | 0,3664 | 0,2721 | 0,79% | 0,104 |
| HAR-QLIKE (2009) | Cổ điển | 1,6457 | 0,4469 | 0,3451 | 0,2521 | 0,75% | 0,254 |
| SHAR (2015) | Hiện đại | 1,6977 | 0,4862 | 0,3903 | 0,3011 | 0,78% | 0,064 |
| GARCH-NN (2018) | Hiện đại (DL) | 1,6683 | 0,4587 | 0,3599 | 0,2830 | 0,75% | 0,112 |
| XGB-HAR (2023) | Hiện đại (ML) | 1,7531 | 0,5332 | 0,4024 | 0,3014 | 0,75% | 0,088 |
| DS-NET-GARCH *(không OVX)* | Tự chỉnh (bước 1) | 1,6432 | 0,4503 | 0,3426 | 0,2580 | 0,76% | 0,254 |
| GJR-OVX *(đối chứng OVX)* | Bản gốc + OVX | **1,6032** | 0,4100 | 0,3005 | 0,2229 | 0,65% | 0,254 |
| **`DS-NET-GARCH-OVX`** | **Đề xuất đầy đủ** | 1,6089 | **0,4076** | **0,2833** | **0,2117** | **0,65%** | **1,000** |

Nhìn từ bảng trên có thể rút ra vài điểm chính:
- Ở khung 21 ngày, `DS-NET-GARCH-OVX` có QLIKE thấp nhất (`0,2833`, MCS $p = 1,000$), thấp hơn `GJR-GARCH` 22,68% ($p = 0,0053$) và thấp hơn chính đối chứng `GJR-OVX` 5,74% ($p = 0,0256$). Khi loại toàn bộ năm 2020, mức giảm so với `GJR-GARCH` vẫn giữ ở 22,21% (`0,2117` so với `0,2721`), còn so với `GJR-OVX` là 5,02%.
- Ở khung 5 ngày, `DS-NET-GARCH-OVX` đứng đầu (`0,4076`, giảm 10,51% QLIKE và 13,23% MAE so với `GJR-GARCH`, đều $p < 0,002$).
- Ở khung 1 ngày, `GJR-OVX` có QLIKE nhỉnh hơn một chút (`1,6032` so với `1,6089`), còn `DS-NET-GARCH-OVX` có MAE thấp hơn nhẹ (+7,45% so với +7,27% trước `GJR-GARCH`). Cả hai đều vượt nhóm không dùng OVX.
- Trọng số $\theta_{\text{OVX}}$ ước lượng giảm dần theo mức độ liên quan trực tiếp với dầu thô WTI: WTI (`0,222`), Brent (`0,128`), Heating Oil (`0,058`), Jet Fuel (`0,038`). Hệ số lan truyền khi giảm $\delta^-$ vẫn giữ trong khoảng `0,053–0,087` ở cả 4 hàng hóa.

---

## 3. Kết quả chi tiết trên từng mặt hàng và khoảng giá 95%

### Dự báo biến động theo từng mặt hàng (`DS-NET-GARCH-OVX` so với `GJR-GARCH 1993`)

| Mặt hàng | Khung | QLIKE ↓ | Giảm QLIKE vs GJR | DM $p$ (QLIKE) | Giảm MAE vs GJR | DM $p$ (MAE) | MCS $p$ ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| WTI Crude | 1 ngày | 1,4859 | +2,65% | 0,0056 | +4,68% | 0,0015 | 0,280 |
| | 5 ngày | 0,3565 | +16,24% | 0,0008 | +10,44% | 0,0003 | 0,134 |
| | 21 ngày | 0,3072 | +30,13% | 0,0104 | +15,90% | 0,0002 | **1,000** |
| Brent Crude | 1 ngày | 1,7493 | +3,17% | 0,0054 | +12,75% | 0,0011 | 0,496 |
| | 5 ngày | 0,3912 | +13,70% | 0,0202 | +20,45% | 0,0028 | **1,000** |
| | 21 ngày | 0,2689 | +23,16% | 0,0174 | +24,00% | 0,0130 | **1,000** |
| Heating Oil | 1 ngày | 1,6035 | +2,20% | 0,0114 | +4,95% | <0,0001 | **1,000** |
| | 5 ngày | 0,4482 | +8,19% | 0,0229 | +9,27% | <0,0001 | **1,000** |
| | 21 ngày | 0,2759 | +19,38% | 0,0663 | +11,35% | 0,0004 | **1,000** |
| Jet Fuel | 1 ngày | 1,6127 | −0,35% | 0,8127 | +6,79% | <0,0001 | 0,864 |
| | 5 ngày | 0,4590 | +1,71% | 0,6982 | +10,98% | <0,0001 | 0,992 |
| | 21 ngày | 0,2958 | +13,31% | 0,1236 | +13,22% | 0,0004 | **1,000** |

Riêng ở Jet Fuel 1 ngày, QLIKE gần như hòa (−0,35%, $p = 0,81$), còn trên 11/12 ô còn lại QLIKE đều giảm. MAE giảm có ý nghĩa thống kê ($p \le 0,013$) ở cả 12/12 ô. Ở khung 21 ngày, cả 4 mặt hàng đều có MCS $p = 1,000$.

### Khoảng giá dự báo 95% (`Adaptive-FHS`, `DS-NET-GARCH-OVX` so với `GJR-GARCH 1993`)

| Mặt hàng | Độ phủ thực tế | Kupiec $p$ | Christoffersen CC $p$ | Winkler (%) ↓ | Giảm Winkler vs GJR | DM $p$ |
|---|---:|---:|---:|---:|---:|---:|
| WTI Crude | 94,90% | 0,813 | 0,947 | 13,83% | +5,54% | <0,0001 |
| Brent Crude | 94,84% | 0,692 | 0,308 | 13,75% | +8,98% | 0,0002 |
| Heating Oil | 94,91% | 0,819 | 0,285 | 14,32% | +4,26% | 0,0001 |
| Jet Fuel | 94,91% | 0,819 | 0,840 | 15,11% | +3,35% | 0,0002 |

Cả 4 mặt hàng đều giữ độ phủ sát 95%, vượt qua cả kiểm định Kupiec lẫn Christoffersen CC ($p > 0,28$), và giảm điểm Winkler từ 3,35% đến 8,98% ($p \le 0,0002$) so với `GJR-GARCH`.

---

## 4. Ý nghĩa các thang đo dùng trong bảng

| Thang đo | Ý nghĩa | Chiều tốt hơn |
|---|---|---|
| QLIKE | Đo sai số tỷ lệ giữa biến động dự báo và thực tế; phạt nặng khi đoán quá thấp vào ngày thị trường sập mạnh. | Nhỏ hơn |
| MAE (%) | Sai số tuyệt đối trung bình giữa độ biến động dự báo và thực tế (tính theo điểm phần trăm). | Nhỏ hơn |
| DM $p$ | Kiểm định Diebold–Mariano xem mức chênh lệch giữa hai mô hình có đáng tin về mặt thống kê hay không. | $p < 0,05$ |
| MCS $p$ | Xác suất mô hình nằm trong nhóm tốt nhất (Model Confidence Set); $p < 0,10$ là bị loại khỏi nhóm này. | Càng gần 1 càng tốt |
| Coverage & Kupiec $p$ | Kiểm tra khoảng giá 95% có bao phủ đúng khoảng 95% số ngày thực tế không. | Sát 95%, $p > 0,05$ |
| Winkler (%) | Kết hợp độ rộng khoảng giá và mức phạt khi giá thực tế rơi ra ngoài khoảng. | Nhỏ hơn |

---

## 5. Biểu đồ kết quả

![So sánh QLIKE 15 mô hình](../outputs/figures/fig1_pooled_qlike_comparison.png)
![Hệ số lan truyền bất đối xứng](../outputs/figures/fig2_asymmetric_spillover_params.png)
![Hiệu chỉnh khoảng giá Adaptive Conformal FHS](../outputs/figures/fig3_adaptive_fhs_calibration.png)
![Khoảng giá 95% dầu Brent 2020-2026](../outputs/figures/fig4_brent_price_intervals_95.png)
![Độ bền theo giai đoạn và chế độ thị trường](../outputs/figures/fig5_subperiod_regime_robustness.png)
