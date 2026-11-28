/*
 * infer.cc - High-Speed Dual-Core ESP-NN Inference Engine on ESP32-S3:
 *   - Copies TFLite flatbuffers into 16B-aligned Octal PSRAM at boot.
 *   - Auto-adapts to model input shape (384x288 / 320x256 / 448x352) & DFL_R (8 / 12 / 16).
 *   - Integer Q8 bilinear LUT resize + direct input int8 quantization (Appendix C3).
 *   - Direct int8-domain post-processing (`decode_edgedet_int8`, Appendix C4, zero per-frame malloc!).
 *   - Dedicated worker task pinned to Core 1 calling `esp_nn_dual_core_enable()` + boot warm-up!
 */
#include "infer.h"
#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_nn_multicore.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "model_config.h"

static const char *TAG = "infer";

static tflite::MicroInterpreter *s_det = nullptr, *s_txt = nullptr;
static unsigned char *s_det_flatbuf = nullptr, *s_txt_flatbuf = nullptr;
static int8_t s_lut[256];
static int8_t s_pad_q = 0;

/* Runtime auto-detected geometry */
static int s_net_w = 384, s_net_h = 288, s_dfl_r = 12;
static int s_dw = 384, s_dh = 288, s_pad_l = 0, s_pad_t = 0;
static float s_lb_scale = 1.2f;
static unsigned int s_det_used_kb = 0, s_txt_used_kb = 0;
static bool s_dual_core = false;

/* Precomputed Q8 bilinear lookup tables (max NET dim <= 512) */
static uint16_t s_xs0[512], s_xs1[512], s_ys0[512], s_ys1[512];
static uint16_t s_wx[512], s_wy[512];

/* Core-1 worker synchronization */
typedef struct {
    const uint8_t *rgb;
    const char *raw_q;
    infer_result_t *res;
    int ret_code;
} infer_job_t;

static SemaphoreHandle_t s_req_mux = nullptr;
static SemaphoreHandle_t s_job_start = nullptr;
static SemaphoreHandle_t s_job_done = nullptr;
static infer_job_t s_job;

static void init_resize_tables(void)
{
    s_lb_scale = fminf((float)s_net_w / (float)IMG_W, (float)s_net_h / (float)IMG_H);
    s_dw = (int)lroundf((float)IMG_W * s_lb_scale);
    s_dh = (int)lroundf((float)IMG_H * s_lb_scale);
    s_pad_l = (s_net_w - s_dw) / 2;
    s_pad_t = (s_net_h - s_dh) / 2;

    for (int d = 0; d < s_dw; d++) {
        float s = ((float)d + 0.5f) * (float)IMG_W / (float)s_dw - 0.5f;
        if (s < 0.f) s = 0.f;
        int a = (int)s;
        s_xs0[d] = (uint16_t)a;
        s_xs1[d] = (uint16_t)(a + 1 < IMG_W ? a + 1 : IMG_W - 1);
        s_wx[d] = (uint16_t)lroundf((s - (float)a) * 255.f);
    }
    for (int d = 0; d < s_dh; d++) {
        float s = ((float)d + 0.5f) * (float)IMG_H / (float)s_dh - 0.5f;
        if (s < 0.f) s = 0.f;
        int a = (int)s;
        s_ys0[d] = (uint16_t)a;
        s_ys1[d] = (uint16_t)(a + 1 < IMG_H ? a + 1 : IMG_H - 1);
        s_wy[d] = (uint16_t)lroundf((s - (float)a) * 255.f);
    }
}

/* Single-pass integer Q8 bilinear resize + LUT quantize directly into TFLite input tensor */
static void resize_and_quantize_to_input(const uint8_t *src, int8_t *dst_q)
{
    if (s_pad_t > 0 || s_pad_l > 0) {
        memset(dst_q, s_pad_q, (size_t)(s_net_w * s_net_h * 3));
    }
    const int sw3 = IMG_W * 3;
    const int nw3 = s_net_w * 3;
    for (int dy = 0; dy < s_dh; dy++) {
        const uint8_t *row0 = src + (int)s_ys0[dy] * sw3;
        const uint8_t *row1 = src + (int)s_ys1[dy] * sw3;
        uint32_t wy1 = s_wy[dy];
        uint32_t wy0 = 255U - wy1;
        int8_t *out_row = dst_q + (dy + s_pad_t) * nw3 + s_pad_l * 3;

        for (int dx = 0; dx < s_dw; dx++) {
            int o0 = (int)s_xs0[dx] * 3;
            int o1 = (int)s_xs1[dx] * 3;
            uint32_t wx1 = s_wx[dx];
            uint32_t wx0 = 255U - wx1;
            uint32_t w00 = wx0 * wy0, w01 = wx1 * wy0, w10 = wx0 * wy1, w11 = wx1 * wy1;

            uint32_t r = (row0[o0 + 0] * w00 + row0[o1 + 0] * w01 + row1[o0 + 0] * w10 + row1[o1 + 0] * w11 + 32512U) / 65025U;
            uint32_t g = (row0[o0 + 1] * w00 + row0[o1 + 1] * w01 + row1[o0 + 1] * w10 + row1[o1 + 1] * w11 + 32512U) / 65025U;
            uint32_t b = (row0[o0 + 2] * w00 + row0[o1 + 2] * w01 + row1[o0 + 2] * w10 + row1[o1 + 2] * w11 + 32512U) / 65025U;

            out_row[dx * 3 + 0] = s_lut[r];
            out_row[dx * 3 + 1] = s_lut[g];
            out_row[dx * 3 + 2] = s_lut[b];
        }
    }
}

static tflite::MicroInterpreter *load_model_psram(
    const unsigned char *flash_data, unsigned int len, int arena_kb, const char *name,
    unsigned char **out_buf, unsigned int *out_used_kb)
{
    static tflite::MicroMutableOpResolver<RESOLVER_SIZE> ops;
    static bool ops_ready = false;
    if (!ops_ready) {
        REGISTER_OPS(ops);
        ops_ready = true;
    }

    unsigned char *ram_copy = (unsigned char *)heap_caps_aligned_alloc(16, len, MALLOC_CAP_SPIRAM);
    if (ram_copy) {
        memcpy(ram_copy, flash_data, len);
        *out_buf = ram_copy;
    }
    const tflite::Model *model = tflite::GetModel(ram_copy ? ram_copy : flash_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "%s: schema mismatch", name);
        return nullptr;
    }
    uint8_t *arena = (uint8_t *)heap_caps_aligned_alloc(16, (size_t)arena_kb * 1024U, MALLOC_CAP_SPIRAM);
    if (!arena) {
        ESP_LOGE(TAG, "%s: failed to alloc %d KB PSRAM arena", name, arena_kb);
        return nullptr;
    }
    auto *it = new tflite::MicroInterpreter(model, ops, arena, (size_t)arena_kb * 1024U);
    if (it->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "%s: AllocateTensors failed!", name);
        return nullptr;
    }
    *out_used_kb = (unsigned int)((it->arena_used_bytes() + 1023U) / 1024U);
    ESP_LOGI(TAG, "%s OK | arena used %u / %d KB", name, *out_used_kb, arena_kb);
    return it;
}

static float deq_txt(const TfLiteTensor *t, int i)
{
    return t->type == kTfLiteInt8 ? ((float)t->data.int8[i] - (float)t->params.zero_point) * t->params.scale : t->data.f[i];
}

static int run_detect_internal(const uint8_t *rgb, det_t *out, int max_out)
{
    TfLiteTensor *in = s_det->input(0);
    resize_and_quantize_to_input(rgb, in->data.int8);

    if (s_det->Invoke() != kTfLiteOk) return -1;

    int n_out = (int)s_det->outputs_size();
    if (n_out >= 4) {
        int H3 = s_net_h / 8, W3 = s_net_w / 8;
        int H4 = s_net_h / 16, W4 = s_net_w / 16;
        int bp3_n = 4 * s_dfl_r * H3 * W3;
        int cp3_n = NUM_CLASSES * H3 * W3;
        int bp4_n = 4 * s_dfl_r * H4 * W4;
        int cp4_n = NUM_CLASSES * H4 * W4;

        TfLiteTensor *t_bp3 = nullptr, *t_cp3 = nullptr, *t_bp4 = nullptr, *t_cp4 = nullptr;
        for (int i = 0; i < 4; i++) {
            TfLiteTensor *t = s_det->output(i);
            int count = 1;
            for (int d = 0; d < t->dims->size; d++) count *= t->dims->data[d];
            if (count == bp3_n) t_bp3 = t;
            else if (count == cp3_n) t_cp3 = t;
            else if (count == bp4_n) t_bp4 = t;
            else if (count == cp4_n) t_cp4 = t;
        }
        if (!t_bp3 || !t_cp3 || !t_bp4 || !t_cp4) return -1;

        int is_nhwc = (t_bp3->dims->size == 4 && t_bp3->dims->data[3] == 4 * s_dfl_r) ? 1 : 0;
        return decode_edgedet_int8(
            t_bp3->data.int8, t_bp3->params.scale, t_bp3->params.zero_point,
            t_cp3->data.int8, t_cp3->params.scale, t_cp3->params.zero_point,
            t_bp4->data.int8, t_bp4->params.scale, t_bp4->params.zero_point,
            t_cp4->data.int8, t_cp4->params.scale, t_cp4->params.zero_point,
            H3, W3, H4, W4, s_dfl_r, 8, 16, is_nhwc,
            s_lb_scale, s_pad_l, s_pad_t, IMG_W, IMG_H,
            DET_CLASS_THRESH, NMS_IOU_SAME, NMS_IOU_CROSS, MIN_BOX_PX,
            out, max_out
        );
    }
    return -1;
}

static int run_intent_internal(const char *norm_q)
{
    int32_t ids[SEQ_LEN];
    tokenize(norm_q, VOCAB_DATA, VOCAB_LEN, ids);
    TfLiteTensor *in = s_txt->input(0);
    for (int i = 0; i < SEQ_LEN; i++) {
        if (in->type == kTfLiteInt32) in->data.i32[i] = ids[i];
        else if (in->type == kTfLiteInt64) in->data.i64[i] = ids[i];
        else if (in->type == kTfLiteFloat32) in->data.f[i] = (float)ids[i];
        else return -1;
    }
    if (s_txt->Invoke() != kTfLiteOk) return -1;
    TfLiteTensor *o = s_txt->output(0);
    int best = 0;
    for (int k = 1; k < NUM_INTENTS; k++) {
        if (deq_txt(o, k) > deq_txt(o, best)) best = k;
    }
    return best;
}

static void infer_worker_task(void *arg)
{
    (void)arg;
    /* Enable ESP-NN Dual-Core SIMD splitting from the exact Core-1 task that runs Invoke()! */
    esp_nn_dual_core_enable();
    s_dual_core = esp_nn_dual_core_active();
    ESP_LOGI(TAG, "Core-1 inference worker started | esp_nn_dual_core_active=%d", (int)s_dual_core);

    /* Boot warm-up Invoke() so caches & scratch buffers are hot before first referee click */
    int64_t tw0 = esp_timer_get_time();
    memset(s_det->input(0)->data.int8, s_pad_q, s_det->input(0)->bytes);
    s_det->Invoke();
    memset(s_txt->input(0)->data.raw, 0, s_txt->input(0)->bytes);
    s_txt->Invoke();
    ESP_LOGI(TAG, "Warm-up Invoke completed in %d ms", (int)((esp_timer_get_time() - tw0) / 1000));
    xSemaphoreGive(s_job_done);

    while (true) {
        xSemaphoreTake(s_job_start, portMAX_DELAY);
        infer_result_t *r = s_job.res;
        memset(r, 0, sizeof(*r));

        int64_t t0 = esp_timer_get_time();
        int nd = run_detect_internal(s_job.rgb, r->dets, MAX_OUT_DETS);
        int64_t t1 = esp_timer_get_time();
        r->ms_det = (int)((t1 - t0) / 1000);
        r->n_dets = nd;

        if (nd < 0) {
            s_job.ret_code = -1;
            xSemaphoreGive(s_job_done);
            continue;
        }

        nlu_normalize(s_job.raw_q ? s_job.raw_q : "", r->norm_q, sizeof(r->norm_q));
        r->raw_intent = -1;
        r->final_intent = -1;
        if (r->norm_q[0] != 0) {
            r->raw_intent = run_intent_internal(r->norm_q);
            r->final_intent = nlu_resolve_intent(r->raw_intent, r->norm_q, r->targets, &r->n_targets);
            make_answer(r->final_intent, r->norm_q, r->dets, r->n_dets, r->answer, sizeof(r->answer));
        }
        int64_t t2 = esp_timer_get_time();
        r->ms_intent = (int)((t2 - t1) / 1000);
        s_job.ret_code = 0;
        xSemaphoreGive(s_job_done);
    }
}

int infer_init(void)
{
    s_det = load_model_psram(DET_MODEL_DATA, DET_MODEL_LEN, DET_ARENA_KB, "detection", &s_det_flatbuf, &s_det_used_kb);
    s_txt = load_model_psram(TXT_MODEL_DATA, TXT_MODEL_LEN, TXT_ARENA_KB, "textcnn", &s_txt_flatbuf, &s_txt_used_kb);
    if (!s_det || !s_txt) return -1;

    TfLiteTensor *in = s_det->input(0);
    if (in->type != kTfLiteInt8 || in->dims->size != 4 || in->dims->data[3] != 3) {
        ESP_LOGE(TAG, "detection: expected int8 NHWC [1,H,W,3] input");
        return -1;
    }
    s_net_h = in->dims->data[1];
    s_net_w = in->dims->data[2];

    /* Auto-detect DFL_R from the largest output tensor (always box_p3 = 4 * R * H3 * W3) */
    int H3 = s_net_h / 8, W3 = s_net_w / 8;
    int max_cnt = 0;
    for (size_t i = 0; i < s_det->outputs_size(); i++) {
        TfLiteTensor *o = s_det->output(i);
        int cnt = 1;
        for (int d = 0; d < o->dims->size; d++) cnt *= o->dims->data[d];
        if (cnt > max_cnt) max_cnt = cnt;
    }
    if (max_cnt > 0 && (max_cnt % (4 * H3 * W3)) == 0) {
        s_dfl_r = max_cnt / (4 * H3 * W3);
    }

    init_resize_tables();
    for (int v = 0; v < 256; v++) {
        float qf = roundf(((float)v / 255.f) / in->params.scale + (float)in->params.zero_point);
        s_lut[v] = (int8_t)(qf < -128.f ? -128 : (qf > 127.f ? 127 : (int)qf));
    }
    s_pad_q = s_lut[114];

    ESP_LOGI(TAG, "Auto-configured Detection: NET=%dx%d (scale=%.2f, pad=%d,%d), DFL_R=%d, vocab=%d",
             s_net_w, s_net_h, s_lb_scale, s_pad_l, s_pad_t, s_dfl_r, VOCAB_LEN);

    s_req_mux = xSemaphoreCreateMutex();
    s_job_start = xSemaphoreCreateBinary();
    s_job_done = xSemaphoreCreateBinary();

    /* Spawn Core-1 worker with stack in internal SRAM (SIMD-safe) and wait for warm-up */
    BaseType_t ok = xTaskCreatePinnedToCore(infer_worker_task, "infer_c1", 16384, nullptr, 6, nullptr, 1);
    if (ok != pdPASS) {
        ESP_LOGE(TAG, "Failed to spawn Core-1 inference worker!");
        return -1;
    }
    xSemaphoreTake(s_job_done, portMAX_DELAY);
    return 0;
}

int infer_execute(const uint8_t *rgb320x240, const char *raw_q, infer_result_t *res)
{
    if (!s_det || !s_txt || !rgb320x240 || !res) return -1;
    xSemaphoreTake(s_req_mux, portMAX_DELAY);
    s_job.rgb = rgb320x240;
    s_job.raw_q = raw_q;
    s_job.res = res;
    s_job.ret_code = -1;
    xSemaphoreGive(s_job_start);
    xSemaphoreTake(s_job_done, portMAX_DELAY);
    int rc = s_job.ret_code;
    xSemaphoreGive(s_req_mux);
    return rc;
}

void infer_get_status(infer_status_t *st)
{
    if (!st) return;
    st->net_w = s_net_w;
    st->net_h = s_net_h;
    st->dfl_r = s_dfl_r;
    st->lb_scale = s_lb_scale;
    st->lb_pad_left = s_pad_l;
    st->lb_pad_top = s_pad_t;
    st->det_arena_used_kb = s_det_used_kb;
    st->txt_arena_used_kb = s_txt_used_kb;
    st->dual_core_active = s_dual_core;
}
