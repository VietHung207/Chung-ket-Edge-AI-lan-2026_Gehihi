/*
 * logic.h - Pure C99 Post-Processing (DFL Decode + INT8 Fast Filter + 2-Stage NMS) & Vietnamese NLU / Answer Engine.
 * Zero ESP-IDF dependencies -> compiles directly with host gcc into test_logic.exe and liblogic.dll / liblogic.so!
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NUM_CLASSES 7   /* bottle, cup, phone, book, mouse, box, toy_car */
#define NUM_INTENTS 5   /* COUNT, EXIST, LIST, LOCATION, OUT_OF_SCOPE */
#define SEQ_LEN     32
#define MAX_TARGETS 7

extern const char *const CLASS_NAMES[NUM_CLASSES];
extern const char *const INTENT_NAMES[NUM_INTENTS];

typedef struct {
    int cls;
    float score, x1, y1, x2, y2; /* normalized 0..1 in 320x240 camera frame */
} det_t;

/* Float EdgeDet decode (1024-candidate pre-NMS pool, per-class thresholds, class-aware + cross-class NMS, min_px filter) */
int decode_edgedet3(const float *box_p3, int bp3_len,
                    const float *cls_p3, int cp3_len,
                    const float *box_p4, int bp4_len,
                    const float *cls_p4, int cp4_len,
                    int H3, int W3, int H4, int W4,
                    int R, int stride3, int stride4,
                    int is_nhwc,
                    float lb_scale, int lb_pad_left, int lb_pad_top,
                    int img_w0, int img_h0,
                    float conf, float iou, det_t *out, int max);

/* Extended float decode with explicit per-class thresholds & cross-class NMS */
int decode_edgedet_ex(const float *box_p3, const float *cls_p3,
                      const float *box_p4, const float *cls_p4,
                      int H3, int W3, int H4, int W4,
                      int R, int stride3, int stride4,
                      int is_nhwc,
                      float lb_scale, int lb_pad_left, int lb_pad_top,
                      int img_w0, int img_h0,
                      const float *cls_thresh, float iou_same, float iou_cross,
                      float min_box_px, det_t *out, int max_out);

/* Fast direct-INT8 EdgeDet decode: filters background cells in int8 BEFORE dequantizing/DFL-decoding! */
int decode_edgedet_int8(const int8_t *box_p3, float bp3_scale, int32_t bp3_zp,
                        const int8_t *cls_p3, float cp3_scale, int32_t cp3_zp,
                        const int8_t *box_p4, float bp4_scale, int32_t bp4_zp,
                        const int8_t *cls_p4, float cp4_scale, int32_t cp4_zp,
                        int H3, int W3, int H4, int W4,
                        int R, int stride3, int stride4,
                        int is_nhwc,
                        float lb_scale, int lb_pad_left, int lb_pad_top,
                        int img_w0, int img_h0,
                        const float *cls_thresh, float iou_same, float iou_cross,
                        float min_box_px, det_t *out, int max_out);

/* Legacy 1-output grid decode kept for backward compatibility */
int decode_grid(const float *g, int H, int W, float conf, float iou, det_t *out, int max);

/* In-place full Vietnamese ASCII normalization + longest-match teencode expansion (buffer should hold >= 512 bytes) */
void normalize_text(char *s);
void nlu_normalize(const char *raw, char *out, size_t out_sz);

/* Tokenize normalized string into SEQ_LEN int32 token IDs (0=pad, 1=unk, vocab[k]->k+2) */
void tokenize(const char *norm, const char *const *vocab, int nv, int32_t ids[SEQ_LEN]);

/* NLU entity extraction & deterministic intent override (OOS objects, OOS_ATTR, LIST cues, generic nouns) */
int nlu_resolve_intent(int raw_intent, const char *norm_q, int *out_targets, int *n_targets);

/* Rich UTF-8 Vietnamese answer generator (3x3 LOCATION grid, multi-instance, LIST with counts, COUNT total) */
void make_answer(int intent, const char *norm_q, const det_t *d, int n, char *out, size_t sz);

#ifdef __cplusplus
}
#endif
