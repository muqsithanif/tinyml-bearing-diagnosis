/*
 * Feature extraction for bearing diagnosis, mirroring bearing/dsp.py step by step:
 * Butterworth high-pass as two biquads, squared envelope, Hann window, real FFT,
 * line strength at shaft / BPFO / BPFI harmonics, and four time-domain statistics.
 * Tests in firmware/test_app compare every output with the Python reference.
 */
#pragma once
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BD_N_TIME 4        /* rms, kurtosis, crest factor, skewness */
#define BD_HARMONICS 3
#define BD_N_ENV (3 * BD_HARMONICS)  /* shaft, BPFO, BPFI x 1..3 */
#define BD_N_FEATURES (BD_N_TIME + BD_N_ENV)
#define BD_N_SECTIONS 2

typedef struct {
    int fs;
    int n;                              /* window length, power of two */
    float sos[BD_N_SECTIONS][5];        /* b0 b1 b2 a1 a2 per biquad (a0 = 1) */
    float state[BD_N_SECTIONS][2];
    float bpfo_order, bpfi_order;       /* fault frequencies as multiples of shaft speed */
    float env_max_hz, search_hz;
    float *hann;                        /* n floats */
    float *work;                        /* n floats, FFT buffer */
    float *band;                        /* scratch for the median */
} bd_ctx_t;

typedef struct {
    int fs, n;
    const float (*sos)[5];
    float bpfo_order, bpfi_order, env_max_hz, search_hz;
} bd_config_t;

esp_err_t bd_init(bd_ctx_t *c, const bd_config_t *cfg);
void bd_deinit(bd_ctx_t *c);

/* Streaming high-pass; state carries over between calls until bd_hp_reset(). */
void bd_hp_reset(bd_ctx_t *c);
void bd_hp_process(bd_ctx_t *c, const float *in, float *out, int len);

void bd_time_features(const float *w, int n, float out[BD_N_TIME]);
esp_err_t bd_envelope_features(bd_ctx_t *c, const float *w_hp, float shaft_hz, float out[BD_N_ENV]);

/* Envelope spectrum magnitude |FFT|/n for bins 0..n/2-1 (left in c->work, also returned). */
const float *bd_envelope_spectrum(bd_ctx_t *c, const float *w_hp);

/* Raw window (w) and its high-passed copy (w_hp) -> 13 features in dsp.FEATURE_NAMES order. */
esp_err_t bd_features(bd_ctx_t *c, const float *w, const float *w_hp, float shaft_hz, float out[BD_N_FEATURES]);

#ifdef __cplusplus
}
#endif
