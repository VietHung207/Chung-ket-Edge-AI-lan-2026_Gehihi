# Chung Kết Edge AI Challenge 2026 — Đội `Gehihi` (Firmware ESP32-S3 + Mô Hình & Pipeline Huấn Luyện)

Repository chính thức nộp Ban Tổ Chức **Vòng Chung Kết Edge AI Challenge 2026 – Lần 2** của đội **`Gehihi`**.

---

## 1. Bảng Đối Chiếu Tuân Thủ Đầy Đủ Quy Định Của BTC (`luatthi.md`)

| Hạng mục quy định của BTC | Thiết kế & Kiểm chứng của Đội `Gehihi` | Trạng thái |
|---|---|---|
| **Nhãn Detect (7 lớp) & Intent (5 lớp)** | Detect: `bottle, cup, phone, book, mouse, box, toy_car` · Intent: `COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE` (giữ nguyên 100% như Vòng Loại). | ✅ Đạt |
| **Chế độ hoạt động (Offline Access Point)** | Hoạt động độc lập **100% Offline SoftAP** (`WIFI_STA_SSID = ""`), không kết nối Internet; toàn bộ xử lý ảnh & ngôn ngữ chạy trực tiếp trên chip `ESP32-S3`.<br>• **SSID:** `GEHIHI-EDGE` · **Mật khẩu:** `Gehihi2026!` · **Web Server:** `http://192.168.4.1/` | ✅ Đạt |
| **Sơ đồ chân Camera OV7670** | Giữ nguyên **100%** như repository mẫu của BTC (`main/cam.c`):<br>`SDA=GPIO16`, `SCL=GPIO17`, `XCLK=GPIO12`, `PCLK=GPIO13`, `HREF=GPIO15`, `VSYNC=GPIO14`, `D0..D7=GPIO4..GPIO11`, `RST->3.3V (-1)`, `PWDN->GND (-1)`. | ✅ Đạt |
| **Giới hạn tham số Detect (`≤ 200.000`)** | **`EdgeDet3-v4`** (`384×288`, `ReLU6`, `DW-Box cb=32`, `DFL R=16`):<br>• `model.parameters()` = **`182.782`**<br>• `model.state_dict()` = **`186.084`**<br>• `.tflite` (`models/det_model.tflite`) = **`181.186`** | ✅ Đạt (`< 200K`) |
| **Giới hạn tham số Intent (`≤ 200.000`)** | **`TextCNN_PT v2.2`** (`DirectGatherEmbedding`, `V=378, E=64, NF=96, K=1..4`):<br>• `model.parameters()` = **`87.941`**<br>• `model.state_dict()` = **`87.941`**<br>• `.tflite` (`models/intent_model.tflite`) = **`87.949`** | ✅ Đạt (`< 200K`) |
| **Tổng tham số 2 mô hình (`≤ 400.000`)** | **`270.723 / 400.000`** (PyTorch) · **`269.135 / 400.000`** (`.tflite` INT8 — chỉ sử dụng **`67,7%`** hạn mức). | ✅ Đạt (`< 400K`) |
| **Thời gian suy luận (`≤ 5,0 giây / câu`)** | Suy luận trên chip `ESP32-S3`: **`~905 ms`** (`Detect ~889 ms + Intent ~16 ms`). Tổng thời gian toàn trình bấm nút `Run` chụp camera `OV7670` và nhận câu trả lời: **`~0,98 giây`** (nhanh gấp **5 lần** trần `5,0 giây`). | ✅ Đạt |
| **Hiển thị bắt buộc trên Giao diện Web** | Giao diện `http://192.168.4.1/` hiển thị trực quan đầy đủ:<br>1. **Đối tượng được phát hiện** (bảng danh sách + vẽ khung Bounding Box).<br>2. **Score** của từng đối tượng.<br>3. **Tổng Latency cho tác vụ Detect và Intent** (`ms`). | ✅ Đạt |

---

## 2. Cấu Trúc Thư Mục Repository

```text
├── CMakeLists.txt                     # Cấu hình gốc dự án ESP-IDF v5.3.1 (build trực tiếp bằng idf.py build)
├── sdkconfig.defaults                 # Cấu hình tối ưu ESP32-S3 240MHz, Octal PSRAM 80MHz, QIO 16MB, ESP-NN Dual-Core
├── partitions.csv                     # Bảng phân vùng Flash 16MB (app factory 6MB)
├── main/                              # Mã nguồn Firmware ESP32-S3 (cam.c, infer.cc, logic.c, main.c, index.html, models/*.cc)
├── binaries/                          # File nhị phân đã biên dịch sẵn (nạp nhanh 1 lệnh bằng esptool.py)
│   └── gehihi_edge_ai_2026_merged.bin # Binary gộp duy nhất nạp tại địa chỉ 0x0
├── models/                            # Toàn bộ trọng số PyTorch (.pt) & mô hình INT8 (.tflite) để BTC kiểm tra
│   ├── det_model.tflite               # EdgeDet3-v4 INT8 (181.186 tham số, 273.87 KB)
│   ├── intent_model.tflite            # TextCNN v2.2 INT8 (87.949 tham số, 102.79 KB)
│   ├── edgedet_v4_best.pt             # Checkpoint PyTorch EdgeDet3-v4 Chung Kết (182.782 tham số)
│   └── edgedet3_vongloai_init.pt      # Checkpoint EdgeDet3 Vòng Loại của đội Gehihi dùng để warm-start (< 200K tham số)
├── notebooks/                         # Notebook huấn luyện end-to-end (Detect & Intent)
│   ├── 01_Gehihi_Train_Detect_EdgeDet3_v4.ipynb
│   └── 02_Gehihi_Train_Intent_TextCNN_v2.ipynb
├── training_pipeline/                 # Mã nguồn Python đầy đủ cho xử lý dữ liệu, huấn luyện & xuất INT8
├── verify_submission_params.py        # Script tự động kiểm chứng tham số .tflite, chân OV7670 & chế độ SoftAP
└── compliance_verification.json       # Kết quả kiểm chứng tự động (PASS_100_PERCENT)
```

---

## 3. Hướng Dẫn Kiểm Chứng Tham Số, Biên Dịch & Nạp Firmware

### Bước 1: Kiểm chứng tự động quy chế BTC (tham số `.tflite`, chân camera OV7670, Offline SoftAP)
```bash
python verify_submission_params.py .
```

### Bước 2A: Biên dịch trực tiếp từ mã nguồn (ESP-IDF v5.3+)
```bash
idf.py set-target esp32s3
idf.py build
idf.py -p COMx flash
```
*(Trên Windows PowerShell có thể chạy `powershell -ExecutionPolicy Bypass -File .\build_and_merge.ps1 -Clean -Flash -Port COMx`).*

### Bước 2B: Hoặc nạp nhanh từ file Binary gộp sẵn (`binaries/gehihi_edge_ai_2026_merged.bin`)
```bash
esptool.py --chip esp32s3 -p COMx -b 460800 write_flash 0x0 binaries/gehihi_edge_ai_2026_merged.bin
```

### Bước 3: Kết nối & Sử dụng tại Bàn Thi Đấu
1. Kết nối Wi-Fi Laptop vào mạng Access Point: **`GEHIHI-EDGE`** (Mật khẩu: **`Gehihi2026!`**).
2. Mở trình duyệt truy cập: **`http://192.168.4.1/`**.
3. Nhập câu hỏi vào ô câu hỏi và nhấn **`📸 Run · Hỏi Camera OV7670 (/ask)`** (hoặc phím `Enter`) theo hiệu lệnh trọng tài.

---

## 4. Nguồn Dữ Liệu & Mô Hình Đã Sử Dụng
- **Dữ liệu:**
  1. Dữ liệu Vòng Loại & gói dữ liệu `train/valid/test` Vòng Chung Kết do BTC cung cấp (kèm `Hot-wheels-recognition.v1i.yolov8`).
  2. **MS COCO 2017** (lọc 5 lớp `bottle, cup, cell phone, book, mouse` và ảnh âm bản chống nhận diện nhầm): https://cocodataset.org/#download (mirror Kaggle: https://www.kaggle.com/datasets/kumapo/coco-2017-val & https://www.kaggle.com/datasets/banuprasadb/coco-minitrain-10k).
  3. **Box Dataset công khai trên Kaggle**: https://www.kaggle.com/datasets/udaysankarmukherjee/box-dataset & **Roboflow Universe** (`Mouse` / `Hot-Wheels`: https://universe.roboflow.com/pnu-og7cn/mouse-vfvw6).
  4. Cảnh tổng hợp tự động bằng code mô phỏng đặc tính quang học cảm biến `OV7670` (`training_pipeline/synth.py`, `ov_sim.py`, `run_v4_closeup_master.py`) và bộ câu hỏi tiếng Việt tổng hợp tự động (`training_pipeline/nlu_gen.py`).
- **Mô hình & Trọng số (`models/`):**
  - **Detection:** `EdgeDet3-v4` (`182.782` tham số `≤ 200K`), khởi tạo warm-start từ mô hình `EdgeDet3` Vòng Loại tự train từ đầu của chính đội `Gehihi` (`models/edgedet3_vongloai_init.pt`, `< 200K` tham số), trọng số cuối tại `models/edgedet_v4_best.pt` & `models/det_model.tflite`.
  - **Intent:** `TextCNN_PT v2.2` (`87.941` tham số `≤ 200K`), train từ đầu (*from scratch*), trọng số cuối tại `models/intent_model.tflite`.
