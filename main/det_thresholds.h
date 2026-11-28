#pragma once
#define NMS_IOU_SAME 0.48f
#define NMS_IOU_CROSS 0.56f
#define MIN_BOX_PX 6.0f
#define MAX_CAND_DETS 1024
#define MAX_OUT_DETS 30
static const float DET_CLASS_THRESH[7] = {
    0.470f /* bottle */,
    0.400f /* cup */,
    0.400f /* phone */,
    0.400f /* book */,
    0.410f /* mouse */,
    0.510f /* box */,
    0.410f /* toy_car */
};
