/*
 * main.c - Rock-Solid Wi-Fi (STA LAN Test + Competition SoftAP) & Edge AI HTTP Server on ESP32-S3:
 *   - Supports connecting to Wi-Fi Router (`CONFIG_WIFI_STA_SSID`, e.g. "Anh Thu") with automatic reconnect
 *     and SoftAP fallback (`GEHIHI-EDGE`), HT20, 14 dBm stable TX power (zero USB LDO droop), WIFI_PS_NONE.
 *   - `GET  /`         : Full Web UI supporting BOTH PC Image Upload (`/run`) AND Direct OV7670 Camera (`/ask`).
 *   - `POST /ask`      : Direct on-device OV7670 capture + Core-1 Dual-Core inference.
 *   - `POST /run`      : Upload 320x240 RGB888 (230,400B) + question from browser to test any image on ESP32-S3!
 *   - `GET  /last.jpg` : JPEG snapshot of exact frame evaluated by `/ask`.
 *   - `GET  /status`   : Mode (STA/AP), IP, RSSI, 3-way parameter counts, heap telemetry, thresholds.
 */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_mac.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "img_converters.h"
#include "nvs_flash.h"
#include "model_config.h"
#include "infer.h"
#include "cam.h"

#define MAX_Q 512
#define BIT_GOT_IP BIT0
#define BIT_FAIL   BIT1

static const char *TAG = "main";
static EventGroupHandle_t s_wifi_ev = NULL;
static char s_ssid[33] = {0};
static char s_ip_str[24] = "192.168.4.1";
static uint8_t s_channel = CONFIG_AP_CHANNEL_FALLBACK;
static bool s_is_ap_mode = false;
static bool s_sta_connected_once = false;
static int s_sta_retry = 0;

static uint8_t *s_run_body = NULL;   /* PSRAM buffer for /run (230,400B RGB + question) */
static uint8_t *s_ask_rgb  = NULL;   /* PSRAM buffer for /ask camera frame */
static SemaphoreHandle_t s_ask_mux = NULL;

static void norm_alnum_lower(const char *src, char *dst, size_t cap)
{
    size_t k = 0;
    for (size_t i = 0; src[i] && k + 1 < cap; i++) {
        unsigned char c = (unsigned char)src[i];
        if (isalnum(c)) dst[k++] = (char)tolower(c);
    }
    dst[k] = 0;
}

static void on_wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    (void)arg;
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_is_ap_mode) return;
        wifi_event_sta_disconnected_t *d = (wifi_event_sta_disconnected_t *)data;
        if (s_sta_connected_once || s_sta_retry < 8) {
            s_sta_retry++;
            ESP_LOGW(TAG, "Wi-Fi STA disconnected (reason=%d), reconnecting (%d)...", d ? d->reason : -1, s_sta_retry);
            esp_wifi_connect();
        } else {
            xEventGroupSetBits(s_wifi_ev, BIT_FAIL);
        }
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = (ip_event_got_ip_t *)data;
        s_sta_retry = 0;
        s_sta_connected_once = true;
        snprintf(s_ip_str, sizeof(s_ip_str), IPSTR, IP2STR(&e->ip_info.ip));
        wifi_ap_record_t ap_info = {0};
        if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
            s_channel = ap_info.primary;
        }
        ESP_LOGW(TAG, "==> STA CONNECTED! Open Browser: http://%s/ (SSID=\"%s\", CH=%u, RSSI=%d dBm)",
                 s_ip_str, s_ssid, s_channel, ap_info.rssi);
        xEventGroupSetBits(s_wifi_ev, BIT_GOT_IP);
    }
}

/* Scan once at boot: picks cleanest SoftAP channel AND resolves exact router SSID if STA configured */
static uint8_t scan_and_resolve_wifi(const char *want_sta_ssid, char *resolved_sta_ssid, size_t cap)
{
    if (want_sta_ssid && want_sta_ssid[0]) {
        strlcpy(resolved_sta_ssid, want_sta_ssid, cap);
    }
    wifi_scan_config_t sc = {
        .show_hidden = false,
        .scan_type = WIFI_SCAN_TYPE_ACTIVE,
        .scan_time.active = { .min = 50, .max = 110 },
    };
    if (esp_wifi_scan_start(&sc, true) != ESP_OK) {
        return CONFIG_AP_CHANNEL_FALLBACK;
    }
    uint16_t n = 32;
    static wifi_ap_record_t rec[32];
    if (esp_wifi_scan_get_ap_records(&n, rec) != ESP_OK) {
        return CONFIG_AP_CHANNEL_FALLBACK;
    }

    if (want_sta_ssid && want_sta_ssid[0]) {
        char want_norm[33];
        norm_alnum_lower(want_sta_ssid, want_norm, sizeof(want_norm));
        bool exact_found = false;
        for (uint16_t k = 0; k < n; k++) {
            const char *cand_s = (const char *)rec[k].ssid;
            ESP_LOGI(TAG, "  Seen AP [%u]: \"%s\" (CH=%u, RSSI=%d dBm)", k, cand_s, rec[k].primary, rec[k].rssi);
            if (strcmp(cand_s, want_sta_ssid) == 0) {
                strlcpy(resolved_sta_ssid, cand_s, cap);
                exact_found = true;
                break;
            }
        }
        if (!exact_found && want_norm[0]) {
            for (uint16_t k = 0; k < n; k++) {
                char cand_norm[33];
                norm_alnum_lower((const char *)rec[k].ssid, cand_norm, sizeof(cand_norm));
                if (strcmp(cand_norm, want_norm) == 0) {
                    strlcpy(resolved_sta_ssid, (const char *)rec[k].ssid, cap);
                    ESP_LOGW(TAG, "Matched router SSID case/space variant: \"%s\" -> \"%s\"", want_sta_ssid, resolved_sta_ssid);
                    break;
                }
            }
        }
    }

#if CONFIG_AP_AUTO_CHANNEL
    const uint8_t cand[3] = {1, 6, 11};
    float best_load = 1e9f;
    uint8_t best_ch = CONFIG_AP_CHANNEL_FALLBACK;
    for (int i = 0; i < 3; i++) {
        float load = 0.f;
        for (uint16_t k = 0; k < n; k++) {
            int d = abs((int)rec[k].primary - (int)cand[i]);
            if (d <= 4) {
                float rssi_w = (float)(rec[k].rssi + 100);
                if (rssi_w < 1.f) rssi_w = 1.f;
                load += rssi_w * (d == 0 ? 1.0f : (float)(5 - d) / 5.0f);
            }
        }
        if (load < best_load) {
            best_load = load;
            best_ch = cand[i];
        }
    }
    return best_ch;
#else
    return CONFIG_AP_CHANNEL_FALLBACK;
#endif
}

static void start_softap(uint8_t ch)
{
    s_is_ap_mode = true;
    s_channel = ch;
    strlcpy(s_ip_str, "192.168.4.1", sizeof(s_ip_str));
    esp_wifi_stop();

#if CONFIG_AP_APPEND_MAC
    uint8_t mac[6] = {0};
    esp_read_mac(mac, ESP_MAC_WIFI_SOFTAP);
    snprintf(s_ssid, sizeof(s_ssid), "%s-%02X%02X", CONFIG_AP_SSID, mac[4], mac[5]);
#else
    strlcpy(s_ssid, CONFIG_AP_SSID, sizeof(s_ssid));
#endif

    wifi_config_t ap = {0};
    strlcpy((char *)ap.ap.ssid, s_ssid, sizeof(ap.ap.ssid));
    strlcpy((char *)ap.ap.password, CONFIG_AP_PASSWORD, sizeof(ap.ap.password));
    ap.ap.ssid_len = (uint8_t)strlen(s_ssid);
    ap.ap.channel = s_channel;
    ap.ap.max_connection = 4;
    ap.ap.beacon_interval = 100;
    ap.ap.authmode = strlen(CONFIG_AP_PASSWORD) >= 8 ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    ap.ap.pairwise_cipher = WIFI_CIPHER_TYPE_CCMP;
    ap.ap.pmf_cfg.required = false;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap));
    ESP_ERROR_CHECK(esp_wifi_set_protocol(WIFI_IF_AP, WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW_HT20));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    esp_wifi_set_inactive_time(WIFI_IF_AP, 600);
    esp_wifi_set_max_tx_power(CONFIG_WIFI_TX_POWER_QDBM);

    int8_t tx_pwr = 0;
    esp_wifi_get_max_tx_power(&tx_pwr);
    ESP_LOGW(TAG, "==> AP READY: SSID=\"%s\" | PASS=\"%s\" | CH=%u (HT20) | TX=%.1f dBm | URL=http://192.168.4.1/",
             s_ssid, CONFIG_AP_PASSWORD, s_channel, tx_pwr * 0.25f);
}

static void wifi_init_smart(void)
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_t *sta_netif = esp_netif_create_default_wifi_sta();
    esp_netif_set_hostname(sta_netif, "gehihi-esp32s3");
    esp_netif_create_default_wifi_ap();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));

    s_wifi_ev = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_wifi_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_wifi_event, NULL));

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_max_tx_power(CONFIG_WIFI_TX_POWER_QDBM);
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    char target_sta[33] = {0};
    uint8_t clean_ap_ch = scan_and_resolve_wifi(CONFIG_WIFI_STA_SSID, target_sta, sizeof(target_sta));
    ESP_ERROR_CHECK(esp_wifi_stop());

    if (strlen(CONFIG_WIFI_STA_SSID) == 0) {
        start_softap(clean_ap_ch);
        return;
    }

    s_is_ap_mode = false;
    strlcpy(s_ssid, target_sta, sizeof(s_ssid));
    wifi_config_t sta = {0};
    strlcpy((char *)sta.sta.ssid, target_sta, sizeof(sta.sta.ssid));
    strlcpy((char *)sta.sta.password, CONFIG_WIFI_STA_PASSWORD, sizeof(sta.sta.password));
    sta.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    sta.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;
    sta.sta.pmf_cfg.capable = true;
    sta.sta.pmf_cfg.required = false;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    esp_wifi_set_max_tx_power(CONFIG_WIFI_TX_POWER_QDBM);

    ESP_LOGI(TAG, "Connecting to Wi-Fi \"%s\"...", target_sta);
    EventBits_t bits = xEventGroupWaitBits(s_wifi_ev, BIT_GOT_IP | BIT_FAIL, pdFALSE, pdFALSE, pdMS_TO_TICKS(15000));
    if (!(bits & BIT_GOT_IP)) {
        ESP_LOGW(TAG, "Could not connect to \"%s\" -> falling back to SoftAP \"%s\"", target_sta, CONFIG_AP_SSID);
        start_softap(clean_ap_ch);
    }
}

static esp_err_t recv_with_deadline(httpd_req_t *req, uint8_t *dst, size_t total_len, int64_t timeout_us)
{
    int64_t deadline = esp_timer_get_time() + timeout_us;
    size_t got = 0;
    while (got < total_len) {
        if (esp_timer_get_time() > deadline) {
            return ESP_ERR_TIMEOUT;
        }
        int r = httpd_req_recv(req, (char *)dst + got, total_len - got);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
        if (r <= 0) return ESP_FAIL;
        got += (size_t)r;
    }
    return ESP_OK;
}

static esp_err_t send_infer_json(httpd_req_t *req, const infer_result_t *res, int ms_cap, bool include_cap)
{
    static char js[4096];
    int ms_total = res->ms_det + res->ms_intent;
    size_t p = 0;
    if (include_cap) {
        p += (size_t)snprintf(js + p, sizeof(js) - p,
                              "{\"ms_cap\":%d,\"ms_det\":%d,\"ms_intent\":%d,\"ms_total\":%d,\"dets\":[",
                              ms_cap, res->ms_det, res->ms_intent, ms_total);
    } else {
        p += (size_t)snprintf(js + p, sizeof(js) - p,
                              "{\"ms_det\":%d,\"ms_intent\":%d,\"ms_total\":%d,\"dets\":[",
                              res->ms_det, res->ms_intent, ms_total);
    }
    for (int i = 0; i < res->n_dets && p + 128 < sizeof(js); i++) {
        const det_t *d = &res->dets[i];
        p += (size_t)snprintf(js + p, sizeof(js) - p,
                              "%s{\"c\":\"%s\",\"s\":%.3f,\"b\":[%.4f,%.4f,%.4f,%.4f]}",
                              i ? "," : "", CLASS_NAMES[d->cls], d->score, d->x1, d->y1, d->x2, d->y2);
    }
    p += (size_t)snprintf(js + p, sizeof(js) - p, "],\"targets\":[");
    for (int i = 0; i < res->n_targets && p + 32 < sizeof(js); i++) {
        p += (size_t)snprintf(js + p, sizeof(js) - p, "%s\"%s\"", i ? "," : "", CLASS_NAMES[res->targets[i]]);
    }
    snprintf(js + p, sizeof(js) - p, "],\"intent\":\"%s\",\"answer\":\"%s\"}",
             res->final_intent >= 0 ? INTENT_NAMES[res->final_intent] : "", res->answer);

    httpd_resp_set_type(req, "application/json; charset=utf-8");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_sendstr(req, js);
}

extern const char index_html[] asm("_binary_index_html_start");
extern const char index_html_end[] asm("_binary_index_html_end");

static esp_err_t index_get(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, index_html, index_html_end - index_html);
}

static esp_err_t ask_post(httpd_req_t *req)
{
    size_t len = req->content_len;
    if (len > MAX_Q) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "question > 512 bytes");
    }
    char q[MAX_Q + 1] = {0};
    if (len > 0 && recv_with_deadline(req, (uint8_t *)q, len, 4000000LL) != ESP_OK) {
        return httpd_resp_send_err(req, HTTPD_408_REQ_TIMEOUT, "recv timeout");
    }
    q[len] = 0;

    if (!camera_is_ready()) {
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "OV7670 camera not ready");
    }

    xSemaphoreTake(s_ask_mux, portMAX_DELAY);
    int ms_cap = 0;
    esp_err_t cap_err = camera_capture_for_ask(s_ask_rgb, &ms_cap);
    if (cap_err != ESP_OK) {
        xSemaphoreGive(s_ask_mux);
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "camera capture failed");
    }

    static infer_result_t res;
    int rc = infer_execute(s_ask_rgb, q, &res);
    xSemaphoreGive(s_ask_mux);

    if (rc != 0) {
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "inference failed");
    }
    ESP_LOGI(TAG, "[/ask] %d dets | cap=%dms det=%dms int=%dms (tot=%dms) | %s -> %s",
             res.n_dets, ms_cap, res.ms_det, res.ms_intent, res.ms_det + res.ms_intent,
             res.final_intent >= 0 ? INTENT_NAMES[res.final_intent] : "-", res.answer);
    return send_infer_json(req, &res, ms_cap, true);
}

static esp_err_t run_post(httpd_req_t *req)
{
    size_t len = req->content_len;
    if (len < 8 || len > IMG_BYTES + MAX_Q) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "invalid /run body size");
    }
    xSemaphoreTake(s_ask_mux, portMAX_DELAY);
    if (recv_with_deadline(req, s_run_body, len, 10000000LL) != ESP_OK) {
        xSemaphoreGive(s_ask_mux);
        return httpd_resp_send_err(req, HTTPD_408_REQ_TIMEOUT, "recv timeout");
    }

    const uint8_t *rgb_ptr = NULL;
    char q_buf[MAX_Q + 1] = {0};

    if (len >= IMG_BYTES) {
        /* Legacy raw 320x240 RGB888 (230,400B) + ASCII question */
        size_t qlen = len - IMG_BYTES;
        if (qlen > MAX_Q) qlen = MAX_Q;
        memcpy(q_buf, s_run_body + IMG_BYTES, qlen);
        q_buf[qlen] = 0;
        rgb_ptr = s_run_body;
    } else {
        /* Fast compressed mode (~14KB instead of 230KB -> 16x faster Wi-Fi upload!):
         * [uint16_be q_len][q_ascii][320x240 JPEG bytes] */
        uint16_t qlen = ((uint16_t)s_run_body[0] << 8) | (uint16_t)s_run_body[1];
        if (qlen > MAX_Q || (size_t)(2 + qlen + 4) > len) {
            xSemaphoreGive(s_ask_mux);
            return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "invalid fast /run header");
        }
        memcpy(q_buf, s_run_body + 2, qlen);
        q_buf[qlen] = 0;
        const uint8_t *jpg_ptr = s_run_body + 2 + qlen;
        size_t jpg_len = len - 2 - qlen;
        if (!fmt2rgb888(jpg_ptr, jpg_len, PIXFORMAT_JPEG, s_ask_rgb)) {
            xSemaphoreGive(s_ask_mux);
            return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "JPEG decode failed");
        }
        rgb_ptr = s_ask_rgb;
    }

    static infer_result_t res;
    int rc = infer_execute(rgb_ptr, q_buf, &res);
    xSemaphoreGive(s_ask_mux);

    if (rc != 0) {
        return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "inference failed");
    }
    ESP_LOGI(TAG, "[/run] %d dets | det=%dms int=%dms (tot=%dms) | %s -> %s",
             res.n_dets, res.ms_det, res.ms_intent, res.ms_det + res.ms_intent,
             res.final_intent >= 0 ? INTENT_NAMES[res.final_intent] : "-", res.answer);
    return send_infer_json(req, &res, 0, false);
}

static esp_err_t last_jpg_get(httpd_req_t *req)
{
    uint8_t *jpg = NULL;
    size_t len = 0;
    if (camera_get_last_jpg(&jpg, &len) != ESP_OK) {
        return httpd_resp_send_err(req, HTTPD_404_NOT_FOUND, "no frame captured yet");
    }
    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    esp_err_t err = httpd_resp_send(req, (const char *)jpg, len);
    free(jpg);
    return err;
}

static esp_err_t status_get(httpd_req_t *req)
{
    infer_status_t st;
    infer_get_status(&st);

    int rssi = 0;
    int sta_cnt = 0;
    if (s_is_ap_mode) {
        wifi_sta_list_t sta_list = {0};
        if (esp_wifi_ap_get_sta_list(&sta_list) == ESP_OK) {
            sta_cnt = sta_list.num;
            if (sta_list.num > 0) rssi = sta_list.sta[0].rssi;
        }
    } else {
        wifi_ap_record_t ap_info = {0};
        if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
            rssi = ap_info.rssi;
            sta_cnt = 1;
        }
    }

    char js[1152];
    snprintf(js, sizeof(js),
             "{"
             "\"mode\":\"%s\",\"ip\":\"%s\",\"ssid\":\"%s\",\"channel\":%u,\"sta_count\":%d,\"sta_rssi\":%d,"
             "\"camera_ok\":%s,\"dual_core_esp_nn\":%s,"
             "\"net_w\":%d,\"net_h\":%d,\"dfl_r\":%d,"
             "\"det_params\":{\"parameters\":%d,\"state_dict\":%d,\"tflite\":%d},"
             "\"txt_params\":%d,\"total_params\":%d,"
             "\"det_arena_used_kb\":%u,\"txt_arena_used_kb\":%u,"
             "\"heap_internal_free\":%u,\"heap_psram_free\":%u,"
             "\"thresholds\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f],"
             "\"uptime_s\":%lld"
             "}",
             s_is_ap_mode ? "AP" : "STA", s_ip_str, s_ssid, s_channel, sta_cnt, rssi,
             camera_is_ready() ? "true" : "false",
             st.dual_core_active ? "true" : "false",
             st.net_w, st.net_h, st.dfl_r,
             DET_PARAMS_TORCH, DET_PARAMS_STATEDICT, DET_PARAMS_TFLITE,
             TXT_PARAMS_TORCH, DET_PARAMS_TORCH + TXT_PARAMS_TORCH,
             st.det_arena_used_kb, st.txt_arena_used_kb,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
             DET_CLASS_THRESH[0], DET_CLASS_THRESH[1], DET_CLASS_THRESH[2],
             DET_CLASS_THRESH[3], DET_CLASS_THRESH[4], DET_CLASS_THRESH[5], DET_CLASS_THRESH[6],
             esp_timer_get_time() / 1000000LL);

    httpd_resp_set_type(req, "application/json; charset=utf-8");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_sendstr(req, js);
}

void app_main(void)
{
    s_ask_mux = xSemaphoreCreateMutex();
    s_run_body = heap_caps_malloc(IMG_BYTES + MAX_Q + 1, MALLOC_CAP_SPIRAM);
    s_ask_rgb  = heap_caps_malloc(IMG_BYTES, MALLOC_CAP_SPIRAM);
    ESP_ERROR_CHECK((s_run_body && s_ask_rgb) ? ESP_OK : ESP_ERR_NO_MEM);

    if (infer_init() != 0) {
        ESP_LOGE(TAG, "Model initialization failed!");
    }

    wifi_init_smart();

    if (camera_web_start() != ESP_OK) {
        ESP_LOGW(TAG, "Camera init failed -> only file upload /run is available");
    }

    httpd_handle_t h;
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 10240;
    cfg.max_open_sockets = 7;
    cfg.lru_purge_enable = true;
    cfg.recv_wait_timeout = 10;
    cfg.send_wait_timeout = 10;
    ESP_ERROR_CHECK(httpd_start(&h, &cfg));
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/", .method = HTTP_GET, .handler = index_get});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/ask", .method = HTTP_POST, .handler = ask_post});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/run", .method = HTTP_POST, .handler = run_post});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/last.jpg", .method = HTTP_GET, .handler = last_jpg_get});
    httpd_register_uri_handler(h, &(httpd_uri_t){.uri = "/status", .method = HTTP_GET, .handler = status_get});

    ESP_LOGI(TAG, "Boot complete | URL=http://%s/ | Internal SRAM free: %u B | PSRAM free: %u B",
             s_ip_str,
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}
