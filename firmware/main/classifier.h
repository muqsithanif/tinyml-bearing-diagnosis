#pragma once
#include <stddef.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t classifier_init(void);
/* features: the 13 values of bd_features(); window: raw samples (raw-CNN model). Only the
 * input matching MODEL_INPUT_FEATURES / MODEL_INPUT_RAW in model_config.h is used. */
esp_err_t classifier_run(const float *features, const float *window, int n, float probs[3]);
size_t classifier_arena_used(void);

#ifdef __cplusplus
}
#endif
