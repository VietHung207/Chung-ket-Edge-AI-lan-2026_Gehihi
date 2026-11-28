# CHANGELOG — `edge-ai-challenge-2026-final` (Đội Gehihi)

## [Final v2.0] — 2026-11-28

### 1. Wi-Fi SoftAP & Mạng (Khắc phục P4, P5, P13)
- **AP-Only tức thì (< 1,2 giây):** Loại bỏ hoàn toàn nhánh chờ kết nối STA 20 giây lúc khởi động; cam kết 100% offline Edge Computing đúng luật chung kết.
- **SSID & Mật khẩu riêng của đội:** Mặc định `GEHIHI-EDGE` / `Gehihi2026!` (`max_connection = 2`, WPA2-PSK), tránh trùng lặp `ESP32S3-INFER` với các đội dùng repo mẫu.
- **Tự động quét chọn kênh sạch khi boot (`pick_cleanest_channel`):** Quét nhanh các AP xung quanh, tính điểm nhiễu chồng lấn trên kênh `1 / 6 / 11` theo RSSI và tự chọn kênh vắng nhất (fallback kênh `11`).
- **Tối ưu RF & LwIP:** Ép băng thông `WIFI_BW_HT20` (tăng độ nhạy thu và xuyên nhiễu ở cự ly 3–5 m so với HT40), bật `11b/g/n`, đặt `esp_wifi_set_max_tx_power(80)` (20 dBm), tắt Wi-Fi Power Save (`WIFI_PS_NONE`).
- **Buffer Wi-Fi/LwIP về SRAM nội (`CONFIG_SPIRAM_TRY_ALLOCATE_WIFI_LWIP=n`):** Tăng `STATIC_RX=16`, `DYNAMIC_RX=64`, `STATIC_TX=32`, `RX_BA_WIN=32`, `TX_BA_WIN=32`, `LWIP_IRAM_OPTIMIZATION=y`, `TCP_WND=32768`, `TCP_SND_BUF=32768`.
- **Chống treo socket HTTP:** Bật `lru_purge_enable = true` và thay vòng `httpd_req_recv` vô hạn bằng deadline cứng `3,0–3,5 giây` (`recv_with_deadline`).

### 2. Camera OV7670 & Endpoint `/ask` Trực Tiếp Trên Mạch (Khắc phục P4)
- **Giữ nguyên 100% sơ đồ chân OV7670 theo quy định BTC:** `SDA=16, SCL=17, XCLK=12, PCLK=13, HREF=15, VSYNC=14, D0..D7=4..11`.
- **Endpoint mới `POST /ask`:** Nhận trực tiếp chuỗi câu hỏi ASCII (~50 byte) thay vì phải upload 230.400 byte RGB888 qua Wi-Fi:
  1. Đặt cờ `s_cam_busy` để luồng `/stream` (cổng 81) tự nhường ngay DMA/CPU/băng thông.
  2. Xả 1 khung hình cũ trong buffer (`esp_camera_fb_get` + `return`) rồi chụp khung hình mới nhất.
  3. Chuyển đổi `RGB565` big-endian sang `RGB888` trực tiếp trên ESP (`rgb565be_to_rgb888`, khớp thứ tự kênh của `frame2jpg`).
  4. Lưu bản nén JPEG của chính khung hình vừa suy luận vào PSRAM để phục vụ `GET /last.jpg`.
- **Giới hạn `/stream` ≤ 5 FPS** và **tắt tự động chạy stream khi mở trang web**.
- **Giữ nguyên `POST /run`** tương thích ngược 100% cho công cụ chấm tự động và `eval_device.py`.
- **Endpoint mới `GET /status`:** Xuất JSON gồm 3 cách đếm tham số, kích thước mạng, trạng thái `esp_nn_dual_core_active`, kênh Wi-Fi, RSSI của laptop (`esp_wifi_ap_get_sta_list`), dung lượng SRAM/PSRAM trống và ngưỡng từng lớp.

### 3. Tăng Tốc Suy Luận TFLite Micro & ESP-NN Dual-Core (Khắc phục P4, P8, P10, P12)
- **Flash & Cache:** Chuyển từ `DIO 4MB` sang **QIO 80 MHz, 16 MB**, tăng `ICACHE` lên **32 KB**, `DCACHE` **64 KB (line 64B)**, phân vùng `factory` 6 MB.
- **Copy Flatbuffer sang Octal PSRAM 80 MHz (`alignas(16)`):** Giảm tranh chấp đọc Flash SPI trong lúc chạy nhân tích chập.
- **Task suy luận riêng ghim cứng Core 1 (`infer_c1`):** Gọi `esp_nn_dual_core_enable()` ngay đầu task để kích hoạt chia tải nhân SIMD sang Core 0 (kết quả bit-exact so với đơn nhân) + chạy 1 lượt warm-up `Invoke()` ngay lúc khởi động.
- **Tự động nhận diện cấu hình mạng lúc boot:** Đọc trực tiếp `NET_W`, `NET_H`, `DFL_R`, `LB_SCALE`, `LB_PAD` từ tensor TFLite (tương thích tức thì cả `384x288 R=12`, `320x256 R=12` và `448x352 R=8`).
- **Tiền xử lý bảng nội suy số nguyên Q8 + LUT Quantize (`resize_and_quantize_to_input`):** Không dùng phép chia/nhân float trên từng pixel, ghi thẳng `int8` vào input tensor (không cần cấp phát buffer trung gian 473 KB).

### 4. Hậu Xử Lý Detection `logic.c` (Khắc phục P3 CRITICAL)
- **Sửa lỗi cắt cụt 64 ứng viên trước NMS:** Nâng vùng đệm ứng viên trước NMS lên `MAX_CAND_DETS = 1024` (kèm cơ chế thay thế ứng viên điểm thấp nhất nếu vượt 1024), chấm dứt hoàn toàn hiện tượng mất vật ở nửa dưới khung hình và mất vật lớn ở tầng P4.
- **Lọc ngưỡng trực tiếp trên miền `int8` (`decode_edgedet_int8`):** Tính trước ngưỡng `q_thr[c]` cho từng lớp, bỏ qua >98% ô nền mà không cần `malloc` hay giải lượng tử hóa 4 mảng float lớn mỗi khung hình.
- **NMS 2 tầng + Lọc nhiễu:** Lọc bỏ box rác `< 6 px`, chạy NMS cùng lớp (`IoU = 0.50`) kết hợp **NMS chéo lớp (`IoU = 0.70`)** và bảng ngưỡng riêng cho từng lớp (`det_thresholds.h`).

### 5. Hiểu Ngôn Ngữ Tự Nhiên `nlu_lexicon.h` & Sinh Câu Trả Lời Giàu Thông Tin (Khắc phục P6, P9)
- **Chuẩn hóa & Mở rộng Teencode dài nhất trước (`nlu_normalize`):** Xử lý chính xác 61 quy tắc viết tắt/teencode (`bn oi` vs `bn`, `ko/k/hok/hong/khg`, `dt/dtdd`, `mk`, `vs`, `j`, `z/v`, loại cụm nền `tren tam vai trang` / `tren ban`).
- **326 thực thể IN_SCOPE & OUT_SCOPE (`NLU_ENTITIES`):** Bắt đầy đủ từ đồng nghĩa và `HELD_OUT` (`iphone`, `dtdd`, `truyen`, `hot wheels`, `binh giu nhiet`), phân biệt chính xác bẫy tiền tố (`binh` vs `binh hoa`/`binh chua chay`, `hop` vs `hop but`, `chuot` vs `day chuot`).
- **Luật ghi đè an toàn (`nlu_resolve_intent`):** Chặn 100% câu hỏi thuộc tính `OOS_ATTR` (`màu gì`, `chất liệu gì`, `giá bao nhiêu`, `của hãng nào`, `dung tích`...) sang `OUT_OF_SCOPE`, nhận diện câu hỏi đếm số loại/nhóm sang `LIST`.
- **Sinh câu trả lời chuẩn UTF-8 (`make_answer`):**
  - `LOCATION`: Lưới 3×3 (`bên trái / ở giữa / bên phải` × `phía trên / ở giữa / phía dưới` / `chính giữa`), liệt kê theo thứ tự trái sang phải cho nhiều vật cùng lớp.
  - `LIST`: Liệt kê kèm số lượng từng loại (`Có 2 loại đối tượng: cốc (2), sách (1).`).
  - `COUNT` / `EXIST`: Hỗ trợ cả câu hỏi đơn lớp, đa lớp (`chai và cốc`) và danh từ chung (`đồ vật / đối tượng`).

### 6. Giao Diện Web Thi Đấu (`index.html`)
- Hiển thị đầy đủ và nổi bật theo đúng quy định BTC: **Đối tượng phát hiện**, **Score từng đối tượng**, và **Tổng Latency (Detect + Intent): X ms** (kèm chi tiết từng khâu).
- Khóa nút chống nhấn đúp khi đang chạy, đồng hồ bấm giờ trực tiếp, phím tắt `Enter`, nhật ký 10 câu hỏi thi đấu và thanh trạng thái tham số / RSSI.
