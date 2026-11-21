/* int8 x int8 -> int32 GEMM with a packed weight layout.
 *
 * Packing: weights are static at inference, so B is rearranged once. Pairs of K rows are
 * interleaved as int16 and N is padded to a multiple of 8:
 *
 *   packed[(kp * Np + j) * 2 + t] = B[2*kp + t][j]      (0 past the edges)
 *
 * One AVX2 _mm256_madd_epi16 then multiplies 16 int16 pairs and adds neighbours, giving
 * a[2kp]*B[2kp][j] + a[2kp+1]*B[2kp+1][j] for 8 columns j at once. The products fit in
 * int16*int16 -> int32 with no saturation (unlike the maddubs u8*s8 path), so results are
 * bit-exact with the naive kernel. */
#include <stdlib.h>
#include <string.h>

#include "qmm.h"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define QMM_X86 1
#endif

static int pad8(int n) { return (n + 7) & ~7; }

void qmm_igemm_naive(int M, int N, int K, const int8_t *A, const int8_t *B, int32_t *C) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++) acc += (int32_t)A[(size_t)i * K + k] * (int32_t)B[(size_t)k * N + j];
            C[(size_t)i * N + j] = acc;
        }
}

size_t qmm_pack_b_size(int K, int N) { return (size_t)((K + 1) / 2) * pad8(N) * 2; }

void qmm_pack_b(int K, int N, const int8_t *B, int16_t *packed) {
    const int Np = pad8(N), KP = (K + 1) / 2;
    memset(packed, 0, sizeof(int16_t) * qmm_pack_b_size(K, N));
    for (int kp = 0; kp < KP; kp++)
        for (int t = 0; t < 2; t++) {
            const int k = 2 * kp + t;
            if (k >= K) continue;
            for (int j = 0; j < N; j++) packed[((size_t)kp * Np + j) * 2 + t] = B[(size_t)k * N + j];
        }
}

static void igemm_packed_scalar(int M, int N, int K, const int8_t *A, const int16_t *Bp, int32_t *C) {
    const int Np = pad8(N), KP = (K + 1) / 2;
    for (int i = 0; i < M; i++) {
        const int8_t *a = A + (size_t)i * K;
        for (int j = 0; j < N; j++) {
            int32_t acc = 0;
            for (int kp = 0; kp < KP; kp++) {
                const int16_t *b = Bp + ((size_t)kp * Np + j) * 2;
                const int32_t a0 = a[2 * kp], a1 = 2 * kp + 1 < K ? a[2 * kp + 1] : 0;
                acc += a0 * b[0] + a1 * b[1];
            }
            C[(size_t)i * N + j] = acc;
        }
    }
}

#ifdef QMM_X86
/* the pair (a[2kp], a[2kp+1]) as one int32 lane, ready to broadcast */
static inline int32_t pair(const int8_t *a, int kp, int K) {
    const uint16_t lo = (uint16_t)(int16_t)a[2 * kp];
    const uint16_t hi = (uint16_t)(int16_t)(2 * kp + 1 < K ? a[2 * kp + 1] : 0);
    return (int32_t)((uint32_t)lo | ((uint32_t)hi << 16));
}

__attribute__((target("avx2")))
static inline void store_cols(int32_t *c, __m256i v, int cols) {
    if (cols <= 0) return;
    if (cols >= 8) { _mm256_storeu_si256((__m256i *)c, v); return; }
    int32_t tmp[8];
    _mm256_storeu_si256((__m256i *)tmp, v);
    memcpy(c, tmp, sizeof(int32_t) * (size_t)cols);
}

/* A is repacked once per call into int32 "pairs" so the inner loop broadcasts straight from
 * memory. Micro-kernel: 4 rows x 16 columns = 8 int32 accumulators; each packed B vector
 * is loaded once and used for 4 rows. */
__attribute__((target("avx2")))
static void igemm_packed_avx2(int M, int N, int K, const int8_t *A, const int16_t *Bp, int32_t *C) {
    const int Np = pad8(N), KP = (K + 1) / 2;
    int32_t *Ap = malloc(sizeof(int32_t) * (size_t)M * KP);
    if (!Ap) { igemm_packed_scalar(M, N, K, A, Bp, C); return; }
    for (int i = 0; i < M; i++)
        for (int kp = 0; kp < KP; kp++) Ap[(size_t)i * KP + kp] = pair(A + (size_t)i * K, kp, K);

    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const int32_t *p0 = Ap + (size_t)i * KP, *p1 = p0 + KP, *p2 = p1 + KP, *p3 = p2 + KP;
        int j = 0;
        for (; j + 16 <= Np; j += 16) {
            __m256i c00 = _mm256_setzero_si256(), c01 = c00, c10 = c00, c11 = c00, c20 = c00, c21 = c00, c30 = c00, c31 = c00;
            for (int kp = 0; kp < KP; kp++) {
                const int16_t *b = Bp + ((size_t)kp * Np + j) * 2;
                const __m256i b0 = _mm256_loadu_si256((const __m256i *)b), b1 = _mm256_loadu_si256((const __m256i *)(b + 16));
                __m256i a = _mm256_set1_epi32(p0[kp]);
                c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(b0, a)); c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(b1, a));
                a = _mm256_set1_epi32(p1[kp]);
                c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(b0, a)); c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(b1, a));
                a = _mm256_set1_epi32(p2[kp]);
                c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(b0, a)); c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(b1, a));
                a = _mm256_set1_epi32(p3[kp]);
                c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(b0, a)); c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(b1, a));
            }
            int32_t *c = C + (size_t)i * N + j;
            const int cols = N - j;
            store_cols(c, c00, cols); store_cols(c + 8, c01, cols - 8); c += N;
            store_cols(c, c10, cols); store_cols(c + 8, c11, cols - 8); c += N;
            store_cols(c, c20, cols); store_cols(c + 8, c21, cols - 8); c += N;
            store_cols(c, c30, cols); store_cols(c + 8, c31, cols - 8);
        }
        for (; j < Np; j += 8) {
            __m256i c0 = _mm256_setzero_si256(), c1 = c0, c2 = c0, c3 = c0;
            for (int kp = 0; kp < KP; kp++) {
                const __m256i b = _mm256_loadu_si256((const __m256i *)(Bp + ((size_t)kp * Np + j) * 2));
                c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(b, _mm256_set1_epi32(p0[kp])));
                c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(b, _mm256_set1_epi32(p1[kp])));
                c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(b, _mm256_set1_epi32(p2[kp])));
                c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(b, _mm256_set1_epi32(p3[kp])));
            }
            const int cols = N - j;
            store_cols(C + (size_t)(i + 0) * N + j, c0, cols);
            store_cols(C + (size_t)(i + 1) * N + j, c1, cols);
            store_cols(C + (size_t)(i + 2) * N + j, c2, cols);
            store_cols(C + (size_t)(i + 3) * N + j, c3, cols);
        }
    }
    for (; i < M; i++) {
        const int32_t *p = Ap + (size_t)i * KP;
        for (int j = 0; j < Np; j += 8) {
            __m256i c = _mm256_setzero_si256();
            for (int kp = 0; kp < KP; kp++) {
                const __m256i b = _mm256_loadu_si256((const __m256i *)(Bp + ((size_t)kp * Np + j) * 2));
                c = _mm256_add_epi32(c, _mm256_madd_epi16(b, _mm256_set1_epi32(p[kp])));
            }
            store_cols(C + (size_t)i * N + j, c, N - j);
        }
    }
    free(Ap);
}
#endif

void qmm_igemm_packed(int M, int N, int K, const int8_t *A, const int16_t *Bp, int32_t *C) {
#ifdef QMM_X86
    if (qmm_has_avx2()) { igemm_packed_avx2(M, N, K, A, Bp, C); return; }
#endif
    igemm_packed_scalar(M, N, K, A, Bp, C);
}
