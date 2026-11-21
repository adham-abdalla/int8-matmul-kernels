/* qmm: float32 and int8 matrix-multiply kernels plus symmetric int8 quantization.
 * All matrices are row-major. C = A (M x K) * B (K x N). */
#ifndef QMM_H
#define QMM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- float32 GEMM ----------------------------------------------------- */
void qmm_sgemm_naive(int M, int N, int K, const float *A, const float *B, float *C);
void qmm_sgemm_tiled(int M, int N, int K, const float *A, const float *B, float *C);
void qmm_sgemm_avx2(int M, int N, int K, const float *A, const float *B, float *C);
/* picks the fastest kernel the CPU supports */
void qmm_sgemm(int M, int N, int K, const float *A, const float *B, float *C);

/* ---- int8 GEMM, int32 accumulate -------------------------------------- */
void qmm_igemm_naive(int M, int N, int K, const int8_t *A, const int8_t *B, int32_t *C);
/* B packed once (weights are static at inference): pairs of K rows interleaved as int16,
 * N padded to a multiple of 8, so one AVX2 madd covers 8 columns x 2 k-steps. */
size_t qmm_pack_b_size(int K, int N);
void qmm_pack_b(int K, int N, const int8_t *B, int16_t *packed);
void qmm_igemm_packed(int M, int N, int K, const int8_t *A, const int16_t *Bp, int32_t *C);
int qmm_has_avx2(void);

/* ---- quantization ----------------------------------------------------- */
/* symmetric: q = clamp(round_half_even(x / scale), -127, 127), scale = max|x| / 127 */
float qmm_quantize_tensor(int n, const float *x, int8_t *q);
/* per output channel (columns of a K x N weight matrix): one scale per column */
void qmm_quantize_columns(int K, int N, const float *W, int8_t *q, float *scales);
void qmm_dequantize(int n, const int8_t *q, float scale, float *x);
/* y[i,j] = acc[i,j] * a_scale * w_scales[j] + bias[j] (bias may be NULL) */
void qmm_requantize(int M, int N, const int32_t *acc, float a_scale, const float *w_scales,
                    const float *bias, float *y);

/* one call: dynamic per-tensor activation quantization + packed int8 GEMM + requantize */
void qmm_linear_int8(int M, int N, int K, const float *X, const int16_t *Wp, const float *w_scales,
                     const float *bias, float *Y, int8_t *scratch_q, int32_t *scratch_acc);

#ifdef __cplusplus
}
#endif
#endif
