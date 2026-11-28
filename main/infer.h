#pragma once
#include <stdbool.h>
#include "logic.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IMG_W 320
#define IMG_H 240
#define IMG_BYTES (IMG_W * IMG_H * 3)

typedef struct {
    int net_w;
    int net_h;
    int dfl_r;
    float lb_scale;
    int lb_pad_left;
    int lb_pad_top;
    unsigned int det_arena_used_kb;
    unsigned int txt_arena_used_kb;
    bool dual_core_active;
} infer_status_t;

typedef struct {
    int n_dets;
    det_t dets[30];
    int raw_intent;
    int final_intent;
    int targets[MAX_TARGETS];
    int n_targets;
    char norm_q[512];
    char answer[512];
    int ms_det;
    int ms_intent;
} infer_result_t;

/* Initialize TFLite Micro models in PSRAM, spawn Core-1 Dual-Core ESP-NN worker, and run warm-up Invoke() */
int infer_init(void);

/* Thread-safe serialized inference executed on Core 1 with ESP-NN dual-core acceleration */
int infer_execute(const uint8_t *rgb320x240, const char *raw_q, infer_result_t *res);

/* Read runtime model & dual-core telemetry for GET /status */
void infer_get_status(infer_status_t *st);

#ifdef __cplusplus
}
#endif
