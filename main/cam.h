#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize OV7670 (pins strictly unchanged!) and start port-81 MJPEG/capture server */
esp_err_t camera_web_start(void);

/* True if OV7670 initialized cleanly at boot */
bool camera_is_ready(void);

/* Pause MJPEG stream, flush 1 stale frame, capture fresh 320x240 RGB565BE -> RGB888,
 * and update cached JPEG for `GET /last.jpg`. Returns capture time in ms via `out_ms_cap`. */
esp_err_t camera_capture_for_ask(uint8_t *out_rgb888, int *out_ms_cap);

/* Copy latest JPEG snapshot captured by `/ask` (caller frees `*out_jpg` with free()) */
esp_err_t camera_get_last_jpg(uint8_t **out_jpg, size_t *out_len);

#ifdef __cplusplus
}
#endif
