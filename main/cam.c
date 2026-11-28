/*
 * cam.c - OV7670 Camera Driver, On-Device `/ask` Frame Capture (RGB565BE -> RGB888), & Throttled Port-81 Stream.
 * HARDWARE PINS ARE STRICTLY UNCHANGED PER COMPETITION RULES:
 *   SDA=16, SCL=17, XCLK=12, PCLK=13, HREF=15, VSYNC=14, D0..D7=GPIO4..11, RST->3.3V, PWDN->GND
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_camera.h"
#include "img_converters.h"
#include "sdkconfig.h"
#include "cam.h"

static const char *TAG = "cam";

/* DO NOT MODIFY CAMERA PINS */
#define CAM_PIN_PWDN   -1
#define CAM_PIN_RESET  -1
#define CAM_PIN_XCLK   12
#define CAM_PIN_SIOD   16
#define CAM_PIN_SIOC   17
#define CAM_PIN_D0      4
#define CAM_PIN_D1      5
#define CAM_PIN_D2      6
#define CAM_PIN_D3      7
#define CAM_PIN_D4      8
#define CAM_PIN_D5      9
#define CAM_PIN_D6     10
#define CAM_PIN_D7     11
#define CAM_PIN_VSYNC  14
#define CAM_PIN_HREF   15
#define CAM_PIN_PCLK   13

#define JPEG_QUALITY_PERCENT  (100 - (CONFIG_CAM_JPEG_QUALITY * 100 / 63))

static bool s_cam_ok = false;
static volatile bool s_cam_busy = false;
static SemaphoreHandle_t s_cam_mux = NULL;
static SemaphoreHandle_t s_jpg_mux = NULL;
static uint8_t *s_last_jpg = NULL;
static size_t s_last_jpg_len = 0;

static const uint8_t OV7670_QUALITY_REGS[][2] = {
    {0x7a,0x20},{0x7b,0x10},{0x7c,0x1e},{0x7d,0x35},{0x7e,0x5a},{0x7f,0x69},{0x80,0x76},{0x81,0x80},
    {0x82,0x88},{0x83,0x8f},{0x84,0x96},{0x85,0xa3},{0x86,0xaf},{0x87,0xc4},{0x88,0xd7},{0x89,0xe8},
    {0x13,0xe0},{0x00,0x00},{0x10,0x00},{0x0d,0x40},{0x14,0x18},{0xa5,0x05},{0xab,0x07},
    {0x24,0xa0},{0x25,0x90},{0x26,0xe5},{0x9f,0x78},{0xa0,0x68},{0xa1,0x03},{0xa6,0xd8},
    {0xa7,0xd8},{0xa8,0xf0},{0xa9,0x90},{0xaa,0x14},{0x13,0xe5},
    {0x0e,0x61},{0x0f,0x4b},{0x16,0x02},{0x1e,0x07},{0x21,0x02},{0x22,0x91},{0x29,0x07},{0x33,0x0b},
    {0x35,0x0b},{0x37,0x1d},{0x38,0x71},{0x39,0x2a},{0x3c,0x78},{0x4d,0x40},{0x4e,0x20},{0x69,0x00},
    {0x74,0x10},{0x8d,0x4f},{0x8e,0x00},{0x8f,0x00},{0x90,0x00},{0x91,0x00},{0x96,0x00},{0x9a,0x00},
    {0xb0,0x84},{0xb1,0x0c},{0xb2,0x0e},{0xb3,0x82},{0xb8,0x0a},
    {0x43,0x0a},{0x44,0xf0},{0x45,0x34},{0x46,0x58},{0x47,0x28},{0x48,0x3a},{0x59,0x88},{0x5a,0x88},
    {0x5b,0x44},{0x5c,0x67},{0x5d,0x49},{0x5e,0x0e},{0x6c,0x0a},{0x6d,0x55},{0x6e,0x11},{0x6f,0x9f},
    {0x6a,0x40},{0x01,0x40},{0x02,0x60},{0x13,0xe7},
    {0x58,0x9e},{0x41,0x08},{0x3f,0x00},{0x75,0x05},{0x76,0xe1},{0x4c,0x00},{0x77,0x01},{0x4b,0x09},
    {0xc9,0x60},{0x41,0x38},{0x56,0x40},{0x34,0x11},{0x3b,0x12},{0xa4,0x88},{0x96,0x00},{0x97,0x30},
    {0x98,0x20},{0x99,0x30},{0x9a,0x84},{0x9b,0x29},{0x9c,0x03},{0x9d,0x4c},{0x9e,0x3f},{0x78,0x04},
    {0x79,0x01},{0xc8,0xf0},{0x79,0x0f},{0xc8,0x00},{0x79,0x10},{0xc8,0x7e},{0x79,0x0a},{0xc8,0x80},
    {0x79,0x0b},{0xc8,0x01},{0x79,0x0c},{0xc8,0x0f},{0x79,0x0d},{0xc8,0x20},{0x79,0x09},{0xc8,0x80},
    {0x79,0x02},{0xc8,0xc0},{0x79,0x03},{0xc8,0x40},{0x79,0x05},{0xc8,0x30},{0x79,0x26},
    {0x14,0x38},{0x4f,0xb3},{0x50,0xb3},{0x51,0x00},{0x52,0x3d},{0x53,0xa7},{0x54,0xe4},{0x3d,0xc0},
};

/* RGB565 big-endian (exact layout output by esp32-camera OV7670 DMA & frame2jpg) -> RGB888 */
static inline void rgb565be_to_rgb888(const uint8_t *s, uint8_t *d, int npix)
{
    for (int i = 0; i < npix; i++) {
        uint8_t hb = s[2 * i], lb = s[2 * i + 1];
        uint8_t r5 = hb >> 3;
        uint8_t g6 = (uint8_t)(((hb & 0x07) << 3) | (lb >> 5));
        uint8_t b5 = lb & 0x1F;
        /* Bit-replicated expansion (matches fmt2rgb888 in esp32-camera) */
        d[3 * i + 0] = (uint8_t)((r5 << 3) | (r5 >> 2));
        d[3 * i + 1] = (uint8_t)((g6 << 2) | (g6 >> 4));
        d[3 * i + 2] = (uint8_t)((b5 << 3) | (b5 >> 2));
    }
}

static esp_err_t camera_init(void)
{
    camera_config_t cfg = {0};
    cfg.ledc_channel = LEDC_CHANNEL_0;
    cfg.ledc_timer   = LEDC_TIMER_0;
    cfg.pin_d0 = CAM_PIN_D0;  cfg.pin_d1 = CAM_PIN_D1;
    cfg.pin_d2 = CAM_PIN_D2;  cfg.pin_d3 = CAM_PIN_D3;
    cfg.pin_d4 = CAM_PIN_D4;  cfg.pin_d5 = CAM_PIN_D5;
    cfg.pin_d6 = CAM_PIN_D6;  cfg.pin_d7 = CAM_PIN_D7;
    cfg.pin_xclk  = CAM_PIN_XCLK;
    cfg.pin_pclk  = CAM_PIN_PCLK;
    cfg.pin_vsync = CAM_PIN_VSYNC;
    cfg.pin_href  = CAM_PIN_HREF;
    cfg.pin_sccb_sda = CAM_PIN_SIOD;
    cfg.pin_sccb_scl = CAM_PIN_SIOC;
    cfg.sccb_i2c_port = 0;
    cfg.pin_pwdn  = CAM_PIN_PWDN;
    cfg.pin_reset = CAM_PIN_RESET;
    cfg.xclk_freq_hz = CONFIG_CAM_XCLK_MHZ * 1000000;
    cfg.pixel_format = PIXFORMAT_RGB565;
    cfg.frame_size   = FRAMESIZE_QVGA;
    cfg.jpeg_quality = CONFIG_CAM_JPEG_QUALITY;
    cfg.fb_count     = 2;
    cfg.fb_location  = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode    = CAMERA_GRAB_LATEST;

    esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init failed 0x%x (%s)", err, esp_err_to_name(err));
        return err;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        ESP_LOGI(TAG, "Sensor PID=0x%02x VER=0x%02x", s->id.PID, s->id.VER);
        extern int SCCB_Write(uint8_t, uint8_t, uint8_t);
        SCCB_Write(s->slv_addr, 0x11, CONFIG_CAM_CLKRC);
        for (size_t i = 0; i < sizeof(OV7670_QUALITY_REGS) / sizeof(OV7670_QUALITY_REGS[0]); i++) {
            SCCB_Write(s->slv_addr, OV7670_QUALITY_REGS[i][0], OV7670_QUALITY_REGS[i][1]);
        }
        int hs = 172, he = 28, vs = 12, ve = 492;
        SCCB_Write(s->slv_addr, 0x17, hs >> 3);
        SCCB_Write(s->slv_addr, 0x18, he >> 3);
        SCCB_Write(s->slv_addr, 0x32, 0x80 | ((he & 7) << 3) | (hs & 7));
        SCCB_Write(s->slv_addr, 0x19, vs >> 2);
        SCCB_Write(s->slv_addr, 0x1a, ve >> 2);
        SCCB_Write(s->slv_addr, 0x03, ((ve & 3) << 2) | (vs & 3));
    }
    return ESP_OK;
}

bool camera_is_ready(void)
{
    return s_cam_ok;
}

esp_err_t camera_capture_for_ask(uint8_t *out_rgb888, int *out_ms_cap)
{
    if (!s_cam_ok || !out_rgb888) return ESP_ERR_INVALID_STATE;
    int64_t t0 = esp_timer_get_time();

    s_cam_busy = true;
    xSemaphoreTake(s_cam_mux, portMAX_DELAY);

    /* Flush both PSRAM DMA ring-buffer frames + brief AEC/AWB settle so close-up/moved objects have crisp exposure */
    for (int k = 0; k < 2; k++) {
        camera_fb_t *stale = esp_camera_fb_get();
        if (stale) esp_camera_fb_return(stale);
    }
    vTaskDelay(pdMS_TO_TICKS(20));

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb || fb->len < 320 * 240 * 2) {
        if (fb) esp_camera_fb_return(fb);
        xSemaphoreGive(s_cam_mux);
        s_cam_busy = false;
        return ESP_FAIL;
    }

    rgb565be_to_rgb888(fb->buf, out_rgb888, 320 * 240);

    /* Encode JPEG of this exact frame for GET /last.jpg */
    uint8_t *jpg = NULL;
    size_t jlen = 0;
    bool ok = frame2jpg(fb, JPEG_QUALITY_PERCENT, &jpg, &jlen);
    esp_camera_fb_return(fb);

    xSemaphoreGive(s_cam_mux);
    s_cam_busy = false;

    if (ok && jpg && jlen > 0) {
        xSemaphoreTake(s_jpg_mux, portMAX_DELAY);
        uint8_t *buf_psram = heap_caps_malloc(jlen, MALLOC_CAP_SPIRAM);
        if (buf_psram) {
            memcpy(buf_psram, jpg, jlen);
            if (s_last_jpg) heap_caps_free(s_last_jpg);
            s_last_jpg = buf_psram;
            s_last_jpg_len = jlen;
        }
        xSemaphoreGive(s_jpg_mux);
        free(jpg);
    } else if (jpg) {
        free(jpg);
    }

    if (out_ms_cap) *out_ms_cap = (int)((esp_timer_get_time() - t0) / 1000);
    return ESP_OK;
}

esp_err_t camera_get_last_jpg(uint8_t **out_jpg, size_t *out_len)
{
    if (!out_jpg || !out_len || !s_jpg_mux) return ESP_ERR_INVALID_STATE;
    xSemaphoreTake(s_jpg_mux, portMAX_DELAY);
    if (!s_last_jpg || s_last_jpg_len == 0) {
        xSemaphoreGive(s_jpg_mux);
        return ESP_ERR_NOT_FOUND;
    }
    uint8_t *cp = heap_caps_malloc(s_last_jpg_len, MALLOC_CAP_SPIRAM);
    if (!cp) {
        xSemaphoreGive(s_jpg_mux);
        return ESP_ERR_NO_MEM;
    }
    memcpy(cp, s_last_jpg, s_last_jpg_len);
    *out_jpg = cp;
    *out_len = s_last_jpg_len;
    xSemaphoreGive(s_jpg_mux);
    return ESP_OK;
}

#define STREAM_BOUNDARY "frameboundary1234567890"
static const char *STREAM_CT   = "multipart/x-mixed-replace;boundary=" STREAM_BOUNDARY;
static const char *STREAM_SEP  = "\r\n--" STREAM_BOUNDARY "\r\n";
static const char *STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t stream_handler(httpd_req_t *req)
{
    esp_err_t res = httpd_resp_set_type(req, STREAM_CT);
    if (res != ESP_OK) return res;
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    while (true) {
        /* Immediately yield camera & Wi-Fi airtime whenever `/ask` or inference is running! */
        if (s_cam_busy) {
            vTaskDelay(pdMS_TO_TICKS(60));
            continue;
        }
        int64_t t_frame = esp_timer_get_time();
        if (xSemaphoreTake(s_cam_mux, pdMS_TO_TICKS(50)) != pdTRUE) {
            vTaskDelay(pdMS_TO_TICKS(40));
            continue;
        }
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) {
            xSemaphoreGive(s_cam_mux);
            res = ESP_FAIL;
            break;
        }
        uint8_t *jpg = NULL;
        size_t len = 0;
        bool ok = frame2jpg(fb, JPEG_QUALITY_PERCENT, &jpg, &len);
        esp_camera_fb_return(fb);
        xSemaphoreGive(s_cam_mux);

        if (!ok) {
            res = ESP_FAIL;
            break;
        }

        char hdr[80];
        size_t hlen = (size_t)snprintf(hdr, sizeof(hdr), STREAM_PART, (unsigned)len);
        res = httpd_resp_send_chunk(req, STREAM_SEP, strlen(STREAM_SEP));
        if (res == ESP_OK) res = httpd_resp_send_chunk(req, hdr, hlen);
        if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)jpg, len);
        free(jpg);
        if (res != ESP_OK) break;

        /* Throttle preview stream to <= 5 FPS (200 ms) so Wi-Fi stays crisp */
        int64_t elapsed_ms = (esp_timer_get_time() - t_frame) / 1000;
        if (elapsed_ms < 200) {
            vTaskDelay(pdMS_TO_TICKS(200 - elapsed_ms));
        }
    }
    return res;
}

static esp_err_t capture_handler(httpd_req_t *req)
{
    if (xSemaphoreTake(s_cam_mux, pdMS_TO_TICKS(1000)) != pdTRUE) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        xSemaphoreGive(s_cam_mux);
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    uint8_t *jpg = NULL;
    size_t len = 0;
    bool ok = frame2jpg(fb, JPEG_QUALITY_PERCENT, &jpg, &len);
    esp_camera_fb_return(fb);
    xSemaphoreGive(s_cam_mux);
    if (!ok) {
        httpd_resp_send_500(req);
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    esp_err_t res = httpd_resp_send(req, (const char *)jpg, len);
    free(jpg);
    return res;
}

esp_err_t camera_web_start(void)
{
    s_cam_mux = xSemaphoreCreateMutex();
    s_jpg_mux = xSemaphoreCreateMutex();
    esp_err_t err = camera_init();
    if (err != ESP_OK) return err;
    s_cam_ok = true;

    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.server_port = 81;
    cfg.ctrl_port = 32769;
    cfg.stack_size = 8192;
    cfg.max_open_sockets = 3;
    cfg.lru_purge_enable = true;
    httpd_handle_t h;
    err = httpd_start(&h, &cfg);
    if (err != ESP_OK) return err;
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/stream", .method = HTTP_GET, .handler = stream_handler});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/capture", .method = HTTP_GET, .handler = capture_handler});
    ESP_LOGI(TAG, "Camera ready (port 81 /stream <=5fps & /capture; /ask uses direct RGB565->RGB888)");
    return ESP_OK;
}
