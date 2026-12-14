/* Firmware DSP vs. Python reference (bearing/dsp.py) on real Paderborn windows. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "unity.h"
#include "bearing_dsp.h"
#include "golden.h"

/* Tolerances, fixed before running: the C side is float32 with a different biquad
 * form (direct form II vs. scipy's transposed form) and a different FFT. */
#define TOL_HP_REL   1e-3f   /* max |error| / RMS of the reference high-pass output */
#define TOL_SPEC_REL 1e-3f   /* max |error| / max of the reference envelope spectrum */
#define TOL_TIME_REL 1e-3f   /* relative error of rms, kurtosis, crest, skewness (abs for skewness) */
#define TOL_ENV_ABS  2e-2f   /* absolute error of the log1p line-strength features */

static bd_ctx_t ctx;

static void setup(const golden_case_t *g)
{
    bd_config_t cfg = {.fs = g->fs, .n = g->n, .sos = g->sos, .bpfo_order = G_BPFO, .bpfi_order = G_BPFI,
                       .env_max_hz = G_ENV_MAX_HZ, .search_hz = G_SEARCH_HZ};
    TEST_ASSERT_EQUAL(ESP_OK, bd_init(&ctx, &cfg));
}

static float rms(const float *x, int n)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)x[i] * x[i];
    return sqrtf(s / n);
}

TEST_CASE("high-pass matches scipy sosfilt", "[dsp]")
{
    for (int c = 0; c < N_GOLDEN; c++) {
        const golden_case_t *g = &GOLDEN[c];
        setup(g);
        float *hp = malloc(g->n * sizeof(float));
        bd_hp_process(&ctx, g->raw, hp, g->n);
        float err = 0;
        for (int i = 0; i < g->n; i++) err = fmaxf(err, fabsf(hp[i] - g->hp[i]));
        float rel = err / rms(g->hp, g->n);
        printf("METRIC hp_rel_err case=\"%s\" value=%.3e\n", g->name, rel);
        free(hp);
        bd_deinit(&ctx);
        TEST_ASSERT_LESS_THAN_FLOAT(TOL_HP_REL, rel);
    }
}

TEST_CASE("envelope spectrum matches numpy rfft", "[dsp]")
{
    for (int c = 0; c < N_GOLDEN; c++) {
        const golden_case_t *g = &GOLDEN[c];
        setup(g);
        const float *spec = bd_envelope_spectrum(&ctx, g->hp);
        float err = 0, ref = 0;
        for (int k = 1; k < g->n_spec; k++) {  /* bin 0 is not used by any feature */
            err = fmaxf(err, fabsf(spec[k] - g->spec[k]));
            ref = fmaxf(ref, g->spec[k]);
        }
        printf("METRIC spec_rel_err case=\"%s\" value=%.3e\n", g->name, err / ref);
        bd_deinit(&ctx);
        TEST_ASSERT_LESS_THAN_FLOAT(TOL_SPEC_REL, err / ref);
    }
}

TEST_CASE("13 features match the Python pipeline", "[dsp]")
{
    for (int c = 0; c < N_GOLDEN; c++) {
        const golden_case_t *g = &GOLDEN[c];
        setup(g);
        float f[BD_N_FEATURES];
        TEST_ASSERT_EQUAL(ESP_OK, bd_features(&ctx, g->raw, g->hp, g->shaft_hz, f));
        float t_err = 0, e_err = 0;
        for (int i = 0; i < BD_N_TIME; i++) {
            float d = fabsf(f[i] - g->feat[i]);
            t_err = fmaxf(t_err, i == 3 ? d : d / fabsf(g->feat[i]));
        }
        for (int i = BD_N_TIME; i < BD_N_FEATURES; i++) e_err = fmaxf(e_err, fabsf(f[i] - g->feat[i]));
        printf("METRIC feat_err case=\"%s\" time_rel=%.3e env_abs=%.3e\n", g->name, t_err, e_err);
        bd_deinit(&ctx);
        TEST_ASSERT_LESS_THAN_FLOAT(TOL_TIME_REL, t_err);
        TEST_ASSERT_LESS_THAN_FLOAT(TOL_ENV_ABS, e_err);
    }
}

TEST_CASE("characteristic orders of bearing 6203", "[dsp]")
{
    /* 8 balls, d = 6.75 mm, D = 28.55 mm: BPFO + BPFI equals the ball count. */
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, 8.0f, G_BPFO + G_BPFI);
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, 3.0543f, G_BPFO);
}
