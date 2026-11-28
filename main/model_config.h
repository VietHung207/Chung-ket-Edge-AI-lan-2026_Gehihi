#pragma once
/* Model & TFLite Micro configuration for Gehihi Final Firmware (384x288 ReLU6 EdgeDet3-v2 + TextCNN v2) */
#include "det_model.h"
#include "textcnn_model.h"
#include "vocab.h"
#include "det_thresholds.h"

#define DET_MODEL_DATA   det_model
#define DET_MODEL_LEN    det_model_len
#define TXT_MODEL_DATA   textcnn_model
#define TXT_MODEL_LEN    textcnn_model_len
#define VOCAB_DATA       vocab
#define VOCAB_LEN        vocab_len

#define DET_ARENA_KB     3072
#define TXT_ARENA_KB     160

#define DET_PARAMS_TORCH      182782
#define DET_PARAMS_STATEDICT  186084
#define DET_PARAMS_TFLITE     181186
#define TXT_PARAMS_TORCH      87941

#define RESOLVER_SIZE    22
#define REGISTER_OPS(r) do { \
    (r).AddConv2D(); (r).AddDepthwiseConv2D(); (r).AddMaxPool2D();     \
    (r).AddAdd(); (r).AddMul(); (r).AddLogistic();                     \
    (r).AddPad(); (r).AddPadV2(); (r).AddStridedSlice();               \
    (r).AddSplit(); (r).AddSplitV(); (r).AddConcatenation();           \
    (r).AddResizeNearestNeighbor(); (r).AddQuantize();                 \
    (r).AddGather(); (r).AddReshape(); (r).AddReduceMax();             \
    (r).AddFullyConnected(); (r).AddExpandDims();                      \
    (r).AddTranspose(); (r).AddDequantize();                           \
} while (0)
