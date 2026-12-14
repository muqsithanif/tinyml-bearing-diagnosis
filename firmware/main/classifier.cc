// int8 inference with TensorFlow Lite Micro (esp-tflite-micro, ESP-NN kernels).
// Input preparation mirrors scripts/train.py exactly: feature standardization with the
// training-set scaler, or per-window z-score of the raw signal; then
// q = round(x / scale + zero_point), saturated to int8, as in run_tflite().
#include "classifier.h"

#include <math.h>

#include "esp_log.h"
#include "model_config.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

namespace {
const char *TAG = "classifier";
const tflite::Model *model = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input = nullptr;
TfLiteTensor *output = nullptr;
alignas(16) uint8_t arena[MODEL_ARENA_BYTES];

inline int8_t quantize(double x, float scale, int zero_point)
{
    long v = lrint(x / scale + zero_point);  // round half to even, like numpy.round
    return (int8_t)(v < -128 ? -128 : v > 127 ? 127 : v);
}
}  // namespace

extern "C" esp_err_t classifier_init(void)
{
    model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "schema %u, expected %d", (unsigned)model->version(), TFLITE_SCHEMA_VERSION);
        return ESP_FAIL;
    }
    static tflite::MicroMutableOpResolver<MODEL_N_OPS> resolver;
    MODEL_ADD_OPS(resolver);
    static tflite::MicroInterpreter interp(model, resolver, arena, sizeof(arena));
    interpreter = &interp;
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed (arena %d bytes)", MODEL_ARENA_BYTES);
        return ESP_ERR_NO_MEM;
    }
    input = interpreter->input(0);
    output = interpreter->output(0);
    ESP_LOGI(TAG, "model %u bytes, arena used %u of %d bytes", (unsigned)g_model_data_len,
             (unsigned)interpreter->arena_used_bytes(), MODEL_ARENA_BYTES);
    return ESP_OK;
}

extern "C" size_t classifier_arena_used(void) { return interpreter ? interpreter->arena_used_bytes() : 0; }

extern "C" esp_err_t classifier_run(const float *features, const float *window, int n, float probs[3])
{
    const float s = input->params.scale;
    const int z = input->params.zero_point;
    int8_t *in = input->data.int8;
#if MODEL_INPUT_FEATURES
    (void)window;
    (void)n;
    for (int i = 0; i < MODEL_N_FEATURES; i++) {
        float x = (features[i] - MODEL_FEATURE_MEAN[i]) / MODEL_FEATURE_STD[i];
        in[i] = quantize(x, s, z);
    }
#else
    (void)features;
    double mean = 0, var = 0;
    for (int i = 0; i < n; i++) mean += window[i];
    mean /= n;
    for (int i = 0; i < n; i++) var += (window[i] - mean) * (window[i] - mean);
    float sd = fmaxf((float)sqrt(var / n), 1e-12f);
    for (int i = 0; i < n; i++) in[i] = quantize((float)((window[i] - mean) / sd), s, z);
#endif
    if (interpreter->Invoke() != kTfLiteOk) return ESP_FAIL;
    for (int k = 0; k < 3; k++) {
        probs[k] = (output->data.int8[k] - output->params.zero_point) * output->params.scale;
    }
    return ESP_OK;
}
