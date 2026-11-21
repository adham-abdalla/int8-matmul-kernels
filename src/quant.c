/* Symmetric int8 quantization (zero point 0), range [-127, 127].
 * -128 is not used so that negation is safe and the grid is symmetric, as in most
 * inference runtimes. Rounding is round-half-to-even (nearbyintf in the default FE_TONEAREST
 * mode), the same rule PyTorch's quantize_per_tensor uses, so results can be compared bit for bit. */
#include <math.h>

#include "qmm.h"

static inline int8_t q8(float x, float inv_scale) {
    float r = nearbyintf(x * inv_scale);
    if (r > 127.0f) r = 127.0f;
    if (r < -127.0f) r = -127.0f;
    return (int8_t)r;
}

float qmm_quantize_tensor(int n, const float *x, int8_t *q) {
    float amax = 0.0f;
    for (int i = 0; i < n; i++) amax = fmaxf(amax, fabsf(x[i]));
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = 1.0f / scale;
    for (int i = 0; i < n; i++) q[i] = q8(x[i], inv);
    return scale;
}

void qmm_quantize_columns(int K, int N, const float *W, int8_t *q, float *scales) {
    for (int j = 0; j < N; j++) {
        float amax = 0.0f;
        for (int k = 0; k < K; k++) amax = fmaxf(amax, fabsf(W[(size_t)k * N + j]));
        scales[j] = amax > 0.0f ? amax / 127.0f : 1.0f;
    }
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N; j++) q[(size_t)k * N + j] = q8(W[(size_t)k * N + j], 1.0f / scales[j]);
}

void qmm_dequantize(int n, const int8_t *q, float scale, float *x) {
    for (int i = 0; i < n; i++) x[i] = (float)q[i] * scale;
}

void qmm_requantize(int M, int N, const int32_t *acc, float a_scale, const float *w_scales, const float *bias, float *y) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            y[(size_t)i * N + j] = (float)acc[(size_t)i * N + j] * (a_scale * w_scales[j]) + (bias ? bias[j] : 0.0f);
}

void qmm_linear_int8(int M, int N, int K, const float *X, const int16_t *Wp, const float *w_scales, const float *bias,
                     float *Y, int8_t *scratch_q, int32_t *scratch_acc) {
    const float a_scale = qmm_quantize_tensor(M * K, X, scratch_q);  /* dynamic: scale from this batch */
    qmm_igemm_packed(M, N, K, scratch_q, Wp, scratch_acc);
    qmm_requantize(M, N, scratch_acc, a_scale, w_scales, bias, Y);
}
