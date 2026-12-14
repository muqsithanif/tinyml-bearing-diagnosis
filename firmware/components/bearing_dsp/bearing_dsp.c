#include "bearing_dsp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "esp_dsp.h"
#include "esp_heap_caps.h"

static int is_pow2(int n) { return n > 0 && (n & (n - 1)) == 0; }

esp_err_t bd_init(bd_ctx_t *c, const bd_config_t *cfg)
{
    if (!is_pow2(cfg->n)) {
        return ESP_ERR_INVALID_ARG;
    }
    memset(c, 0, sizeof(*c));
    c->fs = cfg->fs;
    c->n = cfg->n;
    memcpy(c->sos, cfg->sos, sizeof(c->sos));
    c->bpfo_order = cfg->bpfo_order;
    c->bpfi_order = cfg->bpfi_order;
    c->env_max_hz = cfg->env_max_hz;
    c->search_hz = cfg->search_hz;

    int nb = (int)floorf(c->env_max_hz * c->n / c->fs) + 1;
    c->hann = heap_caps_aligned_alloc(16, c->n * sizeof(float), MALLOC_CAP_8BIT);
    c->work = heap_caps_aligned_alloc(16, c->n * sizeof(float), MALLOC_CAP_8BIT);
    c->band = malloc(nb * sizeof(float));
    if (!c->hann || !c->work || !c->band) {
        bd_deinit(c);
        return ESP_ERR_NO_MEM;
    }
    /* Real FFT of n points = complex FFT of n/2 points + post-processing (esp-dsp fft4real example). */
    esp_err_t err = dsps_fft2r_init_fc32(NULL, c->n >> 1);
    if (err != ESP_OK && err != ESP_ERR_DSP_REINITIALIZED) {
        bd_deinit(c);
        return err;
    }
    err = dsps_fft4r_init_fc32(NULL, c->n >> 1);
    if (err != ESP_OK && err != ESP_ERR_DSP_REINITIALIZED) {
        bd_deinit(c);
        return err;
    }
    dsps_wind_hann_f32(c->hann, c->n);  /* symmetric, same as numpy.hanning */
    bd_hp_reset(c);
    return ESP_OK;
}

void bd_deinit(bd_ctx_t *c)
{
    heap_caps_free(c->hann);
    heap_caps_free(c->work);
    free(c->band);
    c->hann = c->work = c->band = NULL;
}

void bd_hp_reset(bd_ctx_t *c) { memset(c->state, 0, sizeof(c->state)); }

void bd_hp_process(bd_ctx_t *c, const float *in, float *out, int len)
{
    dsps_biquad_f32(in, out, len, c->sos[0], c->state[0]);
    for (int s = 1; s < BD_N_SECTIONS; s++) {
        dsps_biquad_f32(out, out, len, c->sos[s], c->state[s]);
    }
}

void bd_time_features(const float *w, int n, float out[BD_N_TIME])
{
    /* Double accumulators, as numpy computes these statistics in float64. */
    double mean = 0, sq = 0, peak = 0;
    for (int i = 0; i < n; i++) {
        mean += w[i];
        sq += (double)w[i] * w[i];
        double a = fabs(w[i]);
        if (a > peak) peak = a;
    }
    mean /= n;
    double m2 = 0, m3 = 0, m4 = 0;
    for (int i = 0; i < n; i++) {
        double d = w[i] - mean, d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m2 /= n; m3 /= n; m4 /= n;
    double rms = sqrt(sq / n);
    out[0] = (float)rms;
    out[1] = (float)(m4 / fmax(m2 * m2, 1e-24));
    out[2] = (float)(peak / fmax(rms, 1e-12));
    out[3] = (float)(m3 / fmax(pow(m2, 1.5), 1e-24));
}

const float *bd_envelope_spectrum(bd_ctx_t *c, const float *w_hp)
{
    const int n = c->n;
    float *x = c->work;
    double mean = 0;
    for (int i = 0; i < n; i++) {
        x[i] = w_hp[i] * w_hp[i];
        mean += x[i];
    }
    const float m = (float)(mean / n);
    for (int i = 0; i < n; i++) {
        x[i] = (x[i] - m) * c->hann[i];
    }
    dsps_fft2r_fc32(x, n >> 1);
    dsps_bit_rev2r_fc32(x, n >> 1);
    dsps_cplx2real_fc32(x, n >> 1);
    /* x now holds Re/Im pairs of bins 0..n/2-1; overwrite in place with magnitudes. */
    for (int k = 0; k < n / 2; k++) {
        float re = x[2 * k], im = x[2 * k + 1];
        x[k] = sqrtf(re * re + im * im) / n;
    }
    return x;
}

static int cmp_float(const void *a, const void *b)
{
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

esp_err_t bd_envelope_features(bd_ctx_t *c, const float *w_hp, float shaft_hz, float out[BD_N_ENV])
{
    const float *spec = bd_envelope_spectrum(c, w_hp);
    const double df = (double)c->fs / c->n;

    /* Noise floor: median of bins with 0 < f <= env_max_hz (numpy.median semantics). */
    int nb = 0;
    for (int k = 1; k < c->n / 2 && k * df <= c->env_max_hz; k++) {
        c->band[nb++] = spec[k];
    }
    if (nb == 0) return ESP_ERR_INVALID_STATE;
    qsort(c->band, nb, sizeof(float), cmp_float);
    float floor_ = (nb & 1) ? c->band[nb / 2] : 0.5f * (c->band[nb / 2 - 1] + c->band[nb / 2]);
    floor_ = fmaxf(floor_, 1e-20f);

    const double f0s[3] = {shaft_hz, c->bpfo_order * (double)shaft_hz, c->bpfi_order * (double)shaft_hz};
    int j = 0;
    for (int f = 0; f < 3; f++) {
        for (int h = 1; h <= BD_HARMONICS; h++) {
            double target = h * f0s[f];
            float peak = 0;
            int found = 0;
            int k0 = (int)floor((target - c->search_hz) / df) - 1;
            int k1 = (int)ceil((target + c->search_hz) / df) + 1;
            for (int k = k0 < 0 ? 0 : k0; k <= k1 && k < c->n / 2; k++) {
                if (fabs(k * df - target) <= c->search_hz) {
                    if (!found || spec[k] > peak) peak = spec[k];
                    found = 1;
                }
            }
            if (!found) return ESP_ERR_INVALID_STATE;
            out[j++] = log1pf(peak / floor_);
        }
    }
    return ESP_OK;
}

esp_err_t bd_features(bd_ctx_t *c, const float *w, const float *w_hp, float shaft_hz, float out[BD_N_FEATURES])
{
    bd_time_features(w, c->n, out);
    return bd_envelope_features(c, w_hp, shaft_hz, out + BD_N_TIME);
}
