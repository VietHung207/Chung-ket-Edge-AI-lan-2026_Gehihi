# Báo Cáo Kỹ Thuật Tổng Hợp Vòng Chung Kết — Đội `Gehihi`

- **Cuộc thi:** Edge AI Challenge 2026 – Vòng Chung Kết
- **Repository chính thức:** https://github.com/VietHung207/Chung-ket-Edge-AI-lan-2026_Gehihi

---

## 1. Tuân Thủ Quy Định Bắt Buộc Của Ban Tổ Chức

1. **Chế độ Offline Access Point 100%:** Firmware cấu hình `WIFI_STA_SSID = ""` để khởi động thẳng vào SoftAP độc lập **`GEHIHI-EDGE`** (`Gehihi2026!`, `http://192.168.4.1/`), tự động quét chọn kênh sạch `1 / 6 / 11` và giữ ổn định công suất phát RF, không kết nối Internet.
2. **Sơ đồ chân OV7670 giữ nguyên tuyệt đối (`main/cam.c`):** `SDA=16, SCL=17, XCLK=12, PCLK=13, HREF=15, VSYNC=14, D0..D7=4..11, RST->3.3V (-1), PWDN->GND (-1)`.
3. **Hiển thị đầy đủ trên Web UI:** Bảng đối tượng phát hiện kèm khung hình Bounding Box, Score từng đối tượng và **Tổng Latency cho tác vụ Detect và Intent** (`ms`).

---

## 2. Đối Chiếu Ngân Sách Tham Số & Kết Quả Huấn Luyện Mô Hình

### 2.1 Kiểm tra ngân sách tham số theo cả 3 cách đếm (Luật: ≤ 200.000 / model, Tổng ≤ 400.000)

| Mô hình | `model.parameters()` | `model.state_dict()` | `.tflite` weights+bias | Dung lượng `.tflite` | Trạng thái |
|---|---:|---:|---:|---:|---|
| **Detect (`EdgeDet3-v4` 384×288, ReLU6, DW-Box cb=32, DFL R=16)** | **182.782** | **186.084** | **181.186** | **273,9 KB** | ✅ Đạt tuyệt đối (< 200K) |
| **Intent (`TextCNN_PT` v2.2, `DirectGatherEmbedding`, V=378)** | **87.941** | **87.941** | **87.949** | **102,8 KB** | ✅ Đạt tuyệt đối (< 200K) |
| **TỔNG CỘNG (`Detect + Intent`)** | **270.723** | **274.025** | **269.135** | **376,7 KB** | ✅ **Chỉ dùng 67,7% trần 400K** |

### 2.2 Tiến trình tối ưu hóa độ chính xác trên tập Validation mô phỏng cảm biến OV7670

| Phiên bản | Kỹ thuật cải tiến chính | `mAP@0.50` (Validation) | Precision (Tie-break 1) |
|---|---|---:|---:|
| **Baseline (`448×352`)** | Calibration ngẫu nhiên + giới hạn 64 ứng viên trước NMS | `0,2048` | `39,23%` |
| **V1 (`384×288`)** | Lượng tử hóa bằng ảnh đại diện + mở rộng `MAX_CAND_DETS = 1024` | `0,4998` | `63,67%` |
| **V2 (`EdgeDet3-v2`)** | Kết hợp dữ liệu công khai `COCO 2017` + lọc nhiễu nhãn + ghép cảnh đa vật thể | `0,7647` (INT8) | `81,06%` |
| **V3 (`EdgeDet3-v3`)** | Bổ sung đặc trưng vật thể trong suốt, sách/tài liệu trắng, khung hình xoay | `0,7537` (INT8) | `81,81%` |
| **V4 Final (`EdgeDet3-v4`, `DFL R=16`)** | Mở rộng `DFL R=16` (`400px`) đa tỷ lệ xa–gần + xả đệm kép `AEC/AWB` + `NMS_IOU_CROSS=0.56` | **`0,7545 – 0,7642` (INT8)** | **`83,33%`** |

---

## 3. Hiệu Năng Vận Hành Trên Phần Cứng `ESP32-S3-DevKitC-1 N16R8`

- **Độ trễ suy luận trên chip (`Total Latency = Detect + Intent`):**
  - `Detect (EdgeDet3-v4 INT8, Dual-Core ESP-NN SIMD)`: **`~889 – 925 ms`**
  - `Intent (TextCNN v2.2 INT8 + C Lexicon)`: **`~16 – 19 ms`**
  - **Tổng Latency trên chip:** **`~905 – 944 ms` (< 1,0 giây / câu)** — nhanh gấp **5 lần** giới hạn `5.000 ms` của BTC.
- **Độ trễ toàn trình khi chụp trực tiếp từ camera `OV7670` (`/ask`):** **`~0,98 – 1,05 giây`**, còn dư ~`77,7 KB` Internal SRAM và `3,83 MB` PSRAM.
