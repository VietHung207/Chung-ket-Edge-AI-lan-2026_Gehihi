#include "logic.h"
#include "det_thresholds.h"
#include "nlu_lexicon.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const CLASS_NAMES[NUM_CLASSES] = {"bottle", "cup", "phone",  "book",
                                              "mouse",  "box", "toy_car"};
const char *const INTENT_NAMES[NUM_INTENTS] = {"COUNT", "EXIST", "LIST",
                                               "LOCATION", "OUT_OF_SCOPE"};

static const char *const VN_NAMES[NUM_CLASSES] = {
    "chai", "cốc", "điện thoại", "sách", "chuột", "hộp", "xe đồ chơi"};
static const char *const VN_NAMES_CAP[NUM_CLASSES] = {
    "Chai", "Cốc", "Điện thoại", "Sách", "Chuột", "Hộp", "Xe đồ chơi"};

static float sig(float x) { return 1.f / (1.f + expf(-x)); }
static float clamp01(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }

static int by_score_desc(const void *a, const void *b) {
  float d = ((const det_t *)b)->score - ((const det_t *)a)->score;
  return (d > 0.f) - (d < 0.f);
}

static int by_cx_asc(const void *a, const void *b) {
  const det_t *da = (const det_t *)a;
  const det_t *db = (const det_t *)b;
  float cxa = 0.5f * (da->x1 + da->x2);
  float cxb = 0.5f * (db->x1 + db->x2);
  return (cxa > cxb) - (cxa < cxb);
}

static float box_iou(const det_t *a, const det_t *b) {
  float w = fminf(a->x2, b->x2) - fmaxf(a->x1, b->x1);
  float h = fminf(a->y2, b->y2) - fmaxf(a->y1, b->y1);
  if (w <= 0.f || h <= 0.f)
    return 0.f;
  float inter = w * h;
  float u = (a->x2 - a->x1) * (a->y2 - a->y1) +
            (b->x2 - b->x1) * (b->y2 - b->y1) - inter;
  return u > 0.f ? inter / u : 0.f;
}

static float dfl_decode_one(const float *dist, int R) {
  float mx = dist[0];
  for (int i = 1; i < R; i++)
    if (dist[i] > mx)
      mx = dist[i];
  float sum = 0.f, val = 0.f;
  for (int i = 0; i < R; i++) {
    float e = expf(dist[i] - mx);
    sum += e;
    val += e * (float)i;
  }
  return val / sum;
}

/* Insert candidate into bounded pool; if pool is full, replace worst candidate
 * if new score is higher */
static int push_candidate(det_t *pool, int n, int pool_cap, det_t cand) {
  if (n < pool_cap) {
    pool[n] = cand;
    return n + 1;
  }
  int worst = 0;
  float worst_s = pool[0].score;
  for (int i = 1; i < pool_cap; i++) {
    if (pool[i].score < worst_s) {
      worst_s = pool[i].score;
      worst = i;
    }
  }
  if (cand.score > worst_s) {
    pool[worst] = cand;
  }
  return pool_cap;
}

/* Two-stage NMS: class-aware (iou_same) + cross-class duplicate suppression
 * (iou_cross) */
static int nms_two_stage(det_t *d, int n, float iou_same, float iou_cross,
                         det_t *out, int max_out) {
  if (n <= 0 || max_out <= 0)
    return 0;
  qsort(d, (size_t)n, sizeof(det_t), by_score_desc);
  int keep = 0;
  for (int i = 0; i < n && keep < max_out; i++) {
    int ok = 1;
    for (int j = 0; j < keep; j++) {
      float ov = box_iou(&out[j], &d[i]);
      if (out[j].cls == d[i].cls) {
        if (ov > iou_same) {
          ok = 0;
          break;
        }
      } else if (iou_cross > 0.f && ov > iou_cross) {
        ok = 0;
        break;
      }
    }
    if (ok)
      out[keep++] = d[i];
  }
  return keep;
}

static int decode_level_float(const float *box, const float *cls, int H, int W,
                              int R, int stride, int is_nhwc, float lb_scale,
                              int lb_pad_left, int lb_pad_top, int img_w0,
                              int img_h0, const float *cls_thresh,
                              float min_box_px, det_t *pool, int n,
                              int pool_cap) {
  int hw = H * W;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      int cell = y * W + x;
      int best_c = -1;
      float best_score = -1.f;
      for (int c = 0; c < NUM_CLASSES; c++) {
        float logit =
            is_nhwc ? cls[cell * NUM_CLASSES + c] : cls[c * hw + cell];
        float sc = sig(logit);
        if (sc >= cls_thresh[c] && sc > best_score) {
          best_score = sc;
          best_c = c;
        }
      }
      if (best_c < 0)
        continue;

      float dist[4];
      for (int d = 0; d < 4; d++) {
        float bins[24];
        for (int r = 0; r < R; r++) {
          bins[r] = is_nhwc ? box[cell * (4 * R) + d * R + r]
                            : box[(d * R + r) * hw + cell];
        }
        dist[d] = dfl_decode_one(bins, R);
      }
      float ax = ((float)x + 0.5f) * (float)stride;
      float ay = ((float)y + 0.5f) * (float)stride;
      float bx1 =
          ((ax - dist[0] * (float)stride) - (float)lb_pad_left) / lb_scale;
      float by1 =
          ((ay - dist[1] * (float)stride) - (float)lb_pad_top) / lb_scale;
      float bx2 =
          ((ax + dist[2] * (float)stride) - (float)lb_pad_left) / lb_scale;
      float by2 =
          ((ay + dist[3] * (float)stride) - (float)lb_pad_top) / lb_scale;

      if (bx1 < 0.f)
        bx1 = 0.f;
      if (by1 < 0.f)
        by1 = 0.f;
      if (bx2 > (float)img_w0)
        bx2 = (float)img_w0;
      if (by2 > (float)img_h0)
        by2 = (float)img_h0;
      if ((bx2 - bx1) < min_box_px || (by2 - by1) < min_box_px)
        continue;

      det_t cand = {best_c,
                    best_score,
                    clamp01(bx1 / (float)img_w0),
                    clamp01(by1 / (float)img_h0),
                    clamp01(bx2 / (float)img_w0),
                    clamp01(by2 / (float)img_h0)};
      n = push_candidate(pool, n, pool_cap, cand);
    }
  }
  return n;
}

int decode_edgedet_ex(const float *box_p3, const float *cls_p3,
                      const float *box_p4, const float *cls_p4, int H3, int W3,
                      int H4, int W4, int R, int stride3, int stride4,
                      int is_nhwc, float lb_scale, int lb_pad_left,
                      int lb_pad_top, int img_w0, int img_h0,
                      const float *cls_thresh, float iou_same, float iou_cross,
                      float min_box_px, det_t *out, int max_out) {
  const float *th = cls_thresh ? cls_thresh : DET_CLASS_THRESH;
  det_t pool[MAX_CAND_DETS];
  int n = 0;
  n = decode_level_float(box_p3, cls_p3, H3, W3, R, stride3, is_nhwc, lb_scale,
                         lb_pad_left, lb_pad_top, img_w0, img_h0, th,
                         min_box_px, pool, n, MAX_CAND_DETS);
  n = decode_level_float(box_p4, cls_p4, H4, W4, R, stride4, is_nhwc, lb_scale,
                         lb_pad_left, lb_pad_top, img_w0, img_h0, th,
                         min_box_px, pool, n, MAX_CAND_DETS);
  int cap = max_out < MAX_OUT_DETS ? max_out : MAX_OUT_DETS;
  return nms_two_stage(pool, n, iou_same, iou_cross, out, cap);
}

int decode_edgedet3(const float *box_p3, int bp3_len, const float *cls_p3,
                    int cp3_len, const float *box_p4, int bp4_len,
                    const float *cls_p4, int cp4_len, int H3, int W3, int H4,
                    int W4, int R, int stride3, int stride4, int is_nhwc,
                    float lb_scale, int lb_pad_left, int lb_pad_top, int img_w0,
                    int img_h0, float conf, float iou, det_t *out, int max) {
  (void)bp3_len;
  (void)cp3_len;
  (void)bp4_len;
  (void)cp4_len;
  float uniform_th[NUM_CLASSES];
  for (int c = 0; c < NUM_CLASSES; c++)
    uniform_th[c] = conf;
  return decode_edgedet_ex(box_p3, cls_p3, box_p4, cls_p4, H3, W3, H4, W4, R,
                           stride3, stride4, is_nhwc, lb_scale, lb_pad_left,
                           lb_pad_top, img_w0, img_h0,
                           conf > 0.f ? uniform_th : DET_CLASS_THRESH, iou,
                           NMS_IOU_CROSS, MIN_BOX_PX, out, max);
}

static int8_t q_from_conf(float conf, float scale, int32_t zp) {
  if (scale <= 0.f)
    return 127;
  if (conf <= 1e-6f)
    return -128;
  if (conf >= 1.f - 1e-6f)
    return 127;
  float logit = logf(conf / (1.f - conf));
  int q = (int)ceilf(logit / scale - 1e-5f) + (int)zp;
  return (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
}

static int decode_level_int8(const int8_t *box, float b_scale, int32_t b_zp,
                             const int8_t *cls, float c_scale, int32_t c_zp,
                             int H, int W, int R, int stride, int is_nhwc,
                             float lb_scale, int lb_pad_left, int lb_pad_top,
                             int img_w0, int img_h0, const float *cls_thresh,
                             float min_box_px, det_t *pool, int n,
                             int pool_cap) {
  int8_t q_thr[NUM_CLASSES];
  for (int c = 0; c < NUM_CLASSES; c++) {
    q_thr[c] = q_from_conf(cls_thresh[c], c_scale, c_zp);
  }
  int hw = H * W;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      int cell = y * W + x;
      int best_c = -1;
      float best_score = -1.f;
      if (is_nhwc) {
        const int8_t *cp = cls + cell * NUM_CLASSES;
        for (int c = 0; c < NUM_CLASSES; c++) {
          int8_t qv = cp[c];
          if (qv >= q_thr[c]) {
            float sc = sig(((float)qv - (float)c_zp) * c_scale);
            if (sc >= cls_thresh[c] && sc > best_score) {
              best_score = sc;
              best_c = c;
            }
          }
        }
      } else {
        for (int c = 0; c < NUM_CLASSES; c++) {
          int8_t qv = cls[c * hw + cell];
          if (qv >= q_thr[c]) {
            float sc = sig(((float)qv - (float)c_zp) * c_scale);
            if (sc >= cls_thresh[c] && sc > best_score) {
              best_score = sc;
              best_c = c;
            }
          }
        }
      }
      if (best_c < 0)
        continue;

      float dist[4];
      for (int d = 0; d < 4; d++) {
        float bins[24];
        if (is_nhwc) {
          const int8_t *bp = box + cell * (4 * R) + d * R;
          for (int r = 0; r < R; r++)
            bins[r] = ((float)bp[r] - (float)b_zp) * b_scale;
        } else {
          for (int r = 0; r < R; r++)
            bins[r] =
                ((float)box[(d * R + r) * hw + cell] - (float)b_zp) * b_scale;
        }
        dist[d] = dfl_decode_one(bins, R);
      }
      float ax = ((float)x + 0.5f) * (float)stride;
      float ay = ((float)y + 0.5f) * (float)stride;
      float bx1 =
          ((ax - dist[0] * (float)stride) - (float)lb_pad_left) / lb_scale;
      float by1 =
          ((ay - dist[1] * (float)stride) - (float)lb_pad_top) / lb_scale;
      float bx2 =
          ((ax + dist[2] * (float)stride) - (float)lb_pad_left) / lb_scale;
      float by2 =
          ((ay + dist[3] * (float)stride) - (float)lb_pad_top) / lb_scale;

      if (bx1 < 0.f)
        bx1 = 0.f;
      if (by1 < 0.f)
        by1 = 0.f;
      if (bx2 > (float)img_w0)
        bx2 = (float)img_w0;
      if (by2 > (float)img_h0)
        by2 = (float)img_h0;
      if ((bx2 - bx1) < min_box_px || (by2 - by1) < min_box_px)
        continue;

      det_t cand = {best_c,
                    best_score,
                    clamp01(bx1 / (float)img_w0),
                    clamp01(by1 / (float)img_h0),
                    clamp01(bx2 / (float)img_w0),
                    clamp01(by2 / (float)img_h0)};
      n = push_candidate(pool, n, pool_cap, cand);
    }
  }
  return n;
}

int decode_edgedet_int8(const int8_t *box_p3, float bp3_scale, int32_t bp3_zp,
                        const int8_t *cls_p3, float cp3_scale, int32_t cp3_zp,
                        const int8_t *box_p4, float bp4_scale, int32_t bp4_zp,
                        const int8_t *cls_p4, float cp4_scale, int32_t cp4_zp,
                        int H3, int W3, int H4, int W4, int R, int stride3,
                        int stride4, int is_nhwc, float lb_scale,
                        int lb_pad_left, int lb_pad_top, int img_w0, int img_h0,
                        const float *cls_thresh, float iou_same,
                        float iou_cross, float min_box_px, det_t *out,
                        int max_out) {
  const float *th = cls_thresh ? cls_thresh : DET_CLASS_THRESH;
  det_t pool[MAX_CAND_DETS];
  int n = 0;
  n = decode_level_int8(box_p3, bp3_scale, bp3_zp, cls_p3, cp3_scale, cp3_zp,
                        H3, W3, R, stride3, is_nhwc, lb_scale, lb_pad_left,
                        lb_pad_top, img_w0, img_h0, th, min_box_px, pool, n,
                        MAX_CAND_DETS);
  n = decode_level_int8(box_p4, bp4_scale, bp4_zp, cls_p4, cp4_scale, cp4_zp,
                        H4, W4, R, stride4, is_nhwc, lb_scale, lb_pad_left,
                        lb_pad_top, img_w0, img_h0, th, min_box_px, pool, n,
                        MAX_CAND_DETS);
  int cap = max_out < MAX_OUT_DETS ? max_out : MAX_OUT_DETS;
  return nms_two_stage(pool, n, iou_same, iou_cross, out, cap);
}

int decode_grid(const float *g, int H, int W, float conf, float iou, det_t *out,
                int max) {
  const int C = 5 + NUM_CLASSES;
  det_t pool[MAX_CAND_DETS];
  int n = 0;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      const float *v = g + (y * W + x) * C;
      int best = 0;
      for (int k = 1; k < NUM_CLASSES; k++)
        if (v[5 + k] > v[5 + best])
          best = k;
      float sum = 0.f;
      for (int k = 0; k < NUM_CLASSES; k++)
        sum += expf(v[5 + k] - v[5 + best]);
      float score = sig(v[0]) / sum;
      if (score < conf)
        continue;
      float cx = (sig(v[1]) + (float)x) / (float)W;
      float cy = (sig(v[2]) + (float)y) / (float)H;
      float w = sig(v[3]), h = sig(v[4]);
      det_t cand = {best,
                    score,
                    clamp01(cx - w / 2.f),
                    clamp01(cy - h / 2.f),
                    clamp01(cx + w / 2.f),
                    clamp01(cy + h / 2.f)};
      n = push_candidate(pool, n, MAX_CAND_DETS, cand);
    }
  }
  return nms_two_stage(pool, n, iou, 0.f, out, max);
}

/* ====== Token-exact Vietnamese ASCII Normalizer + Teencode Expander ====== */
typedef struct {
  const char *p;
  size_t len;
} tok_slice_t;

static int split_tokens(const char *s, tok_slice_t *toks, int max_toks) {
  int n = 0;
  while (*s && n < max_toks) {
    while (*s == ' ')
      s++;
    if (!*s)
      break;
    const char *start = s;
    while (*s && *s != ' ')
      s++;
    toks[n].p = start;
    toks[n].len = (size_t)(s - start);
    n++;
  }
  return n;
}

static int match_phrase_at(const tok_slice_t *toks, int n_toks, int pos,
                           const char *phrase, int *out_phrase_toks) {
  tok_slice_t pt[16];
  int m = split_tokens(phrase, pt, 16);
  if (out_phrase_toks)
    *out_phrase_toks = m;
  if (m <= 0 || pos + m > n_toks)
    return 0;
  for (int k = 0; k < m; k++) {
    if (toks[pos + k].len != pt[k].len ||
        memcmp(toks[pos + k].p, pt[k].p, pt[k].len) != 0)
      return 0;
  }
  return 1;
}

static int contains_phrase_tokens(const tok_slice_t *toks, int n_toks,
                                  const char *phrase) {
  int m = 0;
  for (int i = 0; i < n_toks; i++) {
    if (match_phrase_at(toks, n_toks, i, phrase, &m))
      return 1;
  }
  return 0;
}

void nlu_normalize(const char *raw, char *out, size_t out_sz) {
  if (!out || out_sz == 0)
    return;
  if (!raw) {
    out[0] = 0;
    return;
  }

  /* Step 1: lowercase, map non-[a-z0-9] -> ' ', collapse spaces */
  char clean[1024];
  size_t j = 0;
  int prev_sp = 1;
  for (const unsigned char *p = (const unsigned char *)raw;
       *p && j + 1 < sizeof(clean); p++) {
    unsigned char c = *p;
    if (c >= 'A' && c <= 'Z')
      c = (unsigned char)(c - 'A' + 'a');
    if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
      clean[j++] = (char)c;
      prev_sp = 0;
    } else if (!prev_sp) {
      clean[j++] = ' ';
      prev_sp = 1;
    }
  }
  if (j > 0 && clean[j - 1] == ' ')
    j--;
  clean[j] = 0;

  /* Step 2: greedy longest-match token replacement (teencode + scene background
   * strip) */
  tok_slice_t toks[128];
  int nt = split_tokens(clean, toks, 128);
  size_t pos = 0;
  out[0] = 0;

  int i = 0;
  while (i < nt) {
    int matched = 0;
    for (int r = 0; r < NLU_NUM_REPL; r++) {
      int L = 0;
      if (match_phrase_at(toks, nt, i, NLU_REPL_RULES[r].pat, &L)) {
        const char *rep = NLU_REPL_RULES[r].rep;
        size_t rlen = strlen(rep);
        if (rlen > 0) {
          if (pos > 0 && pos + 1 < out_sz)
            out[pos++] = ' ';
          if (pos + rlen < out_sz) {
            memcpy(out + pos, rep, rlen);
            pos += rlen;
          }
        }
        i += L;
        matched = 1;
        break;
      }
    }
    if (!matched) {
      if (pos > 0 && pos + 1 < out_sz)
        out[pos++] = ' ';
      if (pos + toks[i].len < out_sz) {
        memcpy(out + pos, toks[i].p, toks[i].len);
        pos += toks[i].len;
      }
      i++;
    }
  }
  out[pos] = 0;
}

void normalize_text(char *s) {
  if (!s)
    return;
  char tmp[512];
  nlu_normalize(s, tmp, sizeof(tmp));
  /* Safe copy back; callers in main.c / test_logic allocate >= MAX_Q (512)
   * bytes or short literals */
  strcpy(s, tmp);
}

void tokenize(const char *norm, const char *const *vocab, int nv,
              int32_t ids[SEQ_LEN]) {
  int n = 0;
  memset(ids, 0, SEQ_LEN * sizeof(int32_t));
  while (*norm && n < SEQ_LEN) {
    while (*norm == ' ')
      norm++;
    size_t len = strcspn(norm, " ");
    if (!len)
      break;
    int id = 1; /* <unk> */
    /* Binary search on sorted vocab[] */
    int lo = 0, hi = nv - 1;
    while (lo <= hi) {
      int mid = (lo + hi) >> 1;
      const char *vw = vocab[mid];
      size_t vlen = strlen(vw);
      size_t mlen = len < vlen ? len : vlen;
      int cmp = memcmp(norm, vw, mlen);
      if (cmp == 0) {
        if (len == vlen) {
          id = mid + 2;
          break;
        }
        cmp = (len < vlen) ? -1 : 1;
      }
      if (cmp < 0)
        hi = mid - 1;
      else
        lo = mid + 1;
    }
    ids[n++] = id;
    norm += len;
  }
}

typedef struct {
  int targets[MAX_TARGETS];
  int n_targets;
  int has_oos_entity;
  int has_attr;
  int has_list_cue;
  int has_generic;
} nlu_info_t;

static void analyze_nlu(const char *norm_q, nlu_info_t *info) {
  memset(info, 0, sizeof(*info));
  tok_slice_t toks[128];
  int nt = split_tokens(norm_q, toks, 128);

  int i = 0;
  while (i < nt) {
    int hit = 0;
    for (int e = 0; e < NLU_NUM_ENTITIES; e++) {
      int L = 0;
      if (match_phrase_at(toks, nt, i, NLU_ENTITIES[e].phrase, &L)) {
        int cid = NLU_ENTITIES[e].cls_id;
        if (cid >= 0) {
          int seen = 0;
          for (int k = 0; k < info->n_targets; k++)
            if (info->targets[k] == cid)
              seen = 1;
          if (!seen && info->n_targets < MAX_TARGETS)
            info->targets[info->n_targets++] = cid;
        } else {
          info->has_oos_entity = 1;
        }
        i += L;
        hit = 1;
        break;
      }
    }
    if (!hit)
      i++;
  }

  for (int k = 0; k < NLU_NUM_ATTR_CUES; k++)
    if (contains_phrase_tokens(toks, nt, NLU_ATTR_CUES[k])) {
      info->has_attr = 1;
      break;
    }
  for (int k = 0; k < NLU_NUM_LIST_CUES; k++)
    if (contains_phrase_tokens(toks, nt, NLU_LIST_CUES[k])) {
      info->has_list_cue = 1;
      break;
    }
  for (int k = 0; k < NLU_NUM_GENERIC; k++)
    if (contains_phrase_tokens(toks, nt, NLU_GENERIC_NOUNS[k])) {
      info->has_generic = 1;
      break;
    }
}

int nlu_resolve_intent(int raw_intent, const char *norm_q, int *out_targets,
                       int *n_targets) {
  nlu_info_t info;
  analyze_nlu(norm_q, &info);
  if (out_targets && n_targets) {
    *n_targets = info.n_targets;
    for (int i = 0; i < info.n_targets; i++)
      out_targets[i] = info.targets[i];
  }

  const int IDX_COUNT = 0, IDX_EXIST = 1, IDX_LIST = 2, IDX_LOC = 3,
            IDX_OOS = 4;
  if (raw_intent < 0 || raw_intent >= NUM_INTENTS)
    raw_intent = IDX_OOS;

  /* (1) Attribute question on any object -> OUT_OF_SCOPE */
  if (info.has_attr &&
      (info.n_targets > 0 || info.has_oos_entity || info.has_generic))
    return IDX_OOS;
  /* (2) Mentions an OOS entity and NO in-scope entity -> OUT_OF_SCOPE */
  if (info.has_oos_entity && info.n_targets == 0)
    return IDX_OOS;
  /* (3) Explicit list/type-count cue without specific single-class entity ->
   * LIST */
  if (info.has_list_cue && info.n_targets == 0 && !info.has_oos_entity)
    return IDX_LIST;
  /* (4) COUNT/EXIST/LOCATION without any in-scope target AND without generic
   * noun -> OUT_OF_SCOPE */
  if ((raw_intent == IDX_COUNT || raw_intent == IDX_EXIST ||
       raw_intent == IDX_LOC) &&
      info.n_targets == 0 && !info.has_generic)
    return IDX_OOS;

  return raw_intent;
}

static void loc_cell_vn(const det_t *b, char *buf, size_t sz) {
  float cx = 0.5f * (b->x1 + b->x2);
  float cy = 0.5f * (b->y1 + b->y2);
  int hx = cx < (1.f / 3.f) ? 0 : (cx < (2.f / 3.f) ? 1 : 2);
  int vy = cy < (1.f / 3.f) ? 0 : (cy < (2.f / 3.f) ? 1 : 2);
  static const char *const H_STR[3] = {"bên trái", "ở giữa", "bên phải"};
  static const char *const V_STR[3] = {"phía trên", "ở giữa", "phía dưới"};

  if (hx == 1 && vy == 1) {
    snprintf(buf, sz, "chính giữa");
  } else if (hx == 1) {
    snprintf(buf, sz, "ở giữa, %s", V_STR[vy]);
  } else if (vy == 1) {
    snprintf(buf, sz, "%s, ở giữa", H_STR[hx]);
  } else {
    snprintf(buf, sz, "%s, %s", H_STR[hx], V_STR[vy]);
  }
}

void make_answer(int intent, const char *norm_q, const det_t *d, int n,
                 char *out, size_t sz) {
  if (!out || sz == 0)
    return;
  nlu_info_t info;
  analyze_nlu(norm_q ? norm_q : "", &info);

  if (intent < 0 || intent >= NUM_INTENTS || intent == 4) {
    snprintf(out, sz, "Câu hỏi nằm ngoài phạm vi.");
    return;
  }

  int counts[NUM_CLASSES] = {0};
  for (int i = 0; i < n; i++) {
    if (d[i].cls >= 0 && d[i].cls < NUM_CLASSES)
      counts[d[i].cls]++;
  }

  /* LIST */
  if (intent == 2) {
    int n_types = 0;
    for (int c = 0; c < NUM_CLASSES; c++)
      if (counts[c] > 0)
        n_types++;
    if (n_types == 0) {
      snprintf(out, sz, "Không phát hiện đối tượng nào.");
      return;
    }
    size_t p = (size_t)snprintf(out, sz, "Có %d loại đối tượng: ", n_types);
    int first = 1;
    for (int c = 0; c < NUM_CLASSES && p < sz; c++) {
      if (counts[c] > 0) {
        p += (size_t)snprintf(out + p, sz - p, "%s%s (%d)", first ? "" : ", ",
                              VN_NAMES[c], counts[c]);
        first = 0;
      }
    }
    if (p < sz)
      snprintf(out + p, sz - p, ".");
    return;
  }

  /* Generic noun fallback (n_targets == 0) */
  if (info.n_targets == 0) {
    int total = 0;
    for (int c = 0; c < NUM_CLASSES; c++)
      total += counts[c];
    if (intent == 0) { /* COUNT */
      if (total == 0) {
        snprintf(out, sz, "Không có đối tượng nào trong ảnh.");
        return;
      }
      size_t p = (size_t)snprintf(out, sz, "Có %d đối tượng: ", total);
      int first = 1;
      for (int c = 0; c < NUM_CLASSES && p < sz; c++) {
        if (counts[c] > 0) {
          p += (size_t)snprintf(out + p, sz - p, "%s%d %s", first ? "" : ", ",
                                counts[c], VN_NAMES[c]);
          first = 0;
        }
      }
      if (p < sz)
        snprintf(out + p, sz - p, ".");
      return;
    }
    if (intent == 1) { /* EXIST */
      if (total == 0)
        snprintf(out, sz, "Không, trong ảnh không có đối tượng nào.");
      else
        snprintf(out, sz, "Có, trong ảnh có %d đối tượng.", total);
      return;
    }
    /* LOCATION generic */
    if (total == 0) {
      snprintf(out, sz, "Không thấy đối tượng nào trong ảnh.");
      return;
    }
    size_t p = (size_t)snprintf(out, sz, "Vị trí: ");
    int first = 1;
    for (int c = 0; c < NUM_CLASSES && p < sz; c++) {
      if (counts[c] > 0) {
        det_t inst[64];
        int m = 0;
        for (int i = 0; i < n && m < 64; i++)
          if (d[i].cls == c)
            inst[m++] = d[i];
        qsort(inst, (size_t)m, sizeof(det_t), by_cx_asc);
        char loc[64];
        loc_cell_vn(&inst[0], loc, sizeof(loc));
        p += (size_t)snprintf(out + p, sz - p, "%s%s ở %s", first ? "" : "; ",
                              VN_NAMES[c], loc);
        first = 0;
      }
    }
    if (p < sz)
      snprintf(out + p, sz - p, " khung hình.");
    return;
  }

  /* Single target class */
  if (info.n_targets == 1) {
    int c = info.targets[0];
    int cnt = counts[c];
    if (intent == 0) { /* COUNT */
      if (cnt > 0)
        snprintf(out, sz, "Có %d %s.", cnt, VN_NAMES[c]);
      else
        snprintf(out, sz, "Không có %s nào trong ảnh.", VN_NAMES[c]);
      return;
    }
    if (intent == 1) { /* EXIST */
      if (cnt > 0)
        snprintf(out, sz, "Có, trong ảnh có %d %s.", cnt, VN_NAMES[c]);
      else
        snprintf(out, sz, "Không, trong ảnh không có %s.", VN_NAMES[c]);
      return;
    }
    /* LOCATION */
    if (cnt == 0) {
      snprintf(out, sz, "Không thấy %s trong ảnh.", VN_NAMES[c]);
      return;
    }
    det_t inst[64];
    int m = 0;
    for (int i = 0; i < n && m < 64; i++)
      if (d[i].cls == c)
        inst[m++] = d[i];
    qsort(inst, (size_t)m, sizeof(det_t), by_cx_asc);
    if (cnt == 1) {
      char loc[64];
      loc_cell_vn(&inst[0], loc, sizeof(loc));
      snprintf(out, sz, "%s nằm %s khung hình.", VN_NAMES_CAP[c], loc);
      return;
    }
    size_t p = (size_t)snprintf(out, sz, "Có %d %s: ", cnt, VN_NAMES[c]);
    int lim = m < 4 ? m : 4;
    for (int idx = 0; idx < lim && p < sz; idx++) {
      char loc[64];
      loc_cell_vn(&inst[idx], loc, sizeof(loc));
      p += (size_t)snprintf(out + p, sz - p, "%s%s thứ %d %s", idx ? "; " : "",
                            VN_NAMES[c], idx + 1, loc);
    }
    if (p < sz)
      snprintf(out + p, sz - p, " khung hình.");
    return;
  }

  /* Multi-target classes */
  if (intent == 0) { /* COUNT */
    size_t p = (size_t)snprintf(out, sz, "Có ");
    for (int k = 0; k < info.n_targets && p < sz; k++) {
      int c = info.targets[k];
      const char *sep =
          (k == 0) ? "" : (k + 1 == info.n_targets ? " và " : ", ");
      p += (size_t)snprintf(out + p, sz - p, "%s%d %s", sep, counts[c],
                            VN_NAMES[c]);
    }
    if (p < sz)
      snprintf(out + p, sz - p, ".");
    return;
  }
  if (intent == 1) { /* EXIST */
    size_t p = (size_t)snprintf(out, sz, "Trong ảnh ");
    for (int k = 0; k < info.n_targets && p < sz; k++) {
      int c = info.targets[k];
      const char *sep = (k == 0) ? "" : ", ";
      if (counts[c] > 0)
        p += (size_t)snprintf(out + p, sz - p, "%scó %d %s", sep, counts[c],
                              VN_NAMES[c]);
      else
        p += (size_t)snprintf(out + p, sz - p, "%skhông có %s", sep,
                              VN_NAMES[c]);
    }
    if (p < sz)
      snprintf(out + p, sz - p, ".");
    return;
  }
  /* LOCATION multi-target */
  size_t p = (size_t)snprintf(out, sz, "Vị trí: ");
  for (int k = 0; k < info.n_targets && p < sz; k++) {
    int c = info.targets[k];
    const char *sep = (k == 0) ? "" : "; ";
    if (counts[c] == 0) {
      p += (size_t)snprintf(out + p, sz - p, "%skhông thấy %s", sep,
                            VN_NAMES[c]);
    } else {
      det_t inst[64];
      int m = 0;
      for (int i = 0; i < n && m < 64; i++)
        if (d[i].cls == c)
          inst[m++] = d[i];
      qsort(inst, (size_t)m, sizeof(det_t), by_cx_asc);
      char loc[64];
      loc_cell_vn(&inst[0], loc, sizeof(loc));
      p +=
          (size_t)snprintf(out + p, sz - p, "%s%s ở %s", sep, VN_NAMES[c], loc);
    }
  }
  if (p < sz)
    snprintf(out + p, sz - p, " khung hình.");
}
