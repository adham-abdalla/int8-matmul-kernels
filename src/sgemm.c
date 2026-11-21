/* float32 GEMM, three steps from textbook to vectorized. */
#include <stdlib.h>
#include <string.h>

#include "qmm.h"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define QMM_X86 1
#endif

/* 1. textbook i-j-k: the inner loop walks B down a column, one cache line per element */
void qmm_sgemm_naive(int M, int N, int K, const float *A, const float *B, float *C) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = acc;
        }
}

/* 2. i-k-j order inside cache blocks: B and C are read along rows (unit stride) and a
 *    block of B is reused across many rows of A while it is still in L1/L2. */
#define TM 64
#define TN 256
#define TK 128
void qmm_sgemm_tiled(int M, int N, int K, const float *restrict A, const float *restrict B, float *restrict C) {
    memset(C, 0, sizeof(float) * (size_t)M * N);
    for (int i0 = 0; i0 < M; i0 += TM)
        for (int k0 = 0; k0 < K; k0 += TK)
            for (int j0 = 0; j0 < N; j0 += TN) {
                const int i1 = i0 + TM < M ? i0 + TM : M, k1 = k0 + TK < K ? k0 + TK : K, j1 = j0 + TN < N ? j0 + TN : N;
                for (int i = i0; i < i1; i++)
                    for (int k = k0; k < k1; k++) {
                        const float a = A[(size_t)i * K + k];
                        const float *b = B + (size_t)k * N;
                        float *c = C + (size_t)i * N;
                        for (int j = j0; j < j1; j++) c[j] += a * b[j];
                    }
            }
}

int qmm_has_avx2(void) {
#ifdef QMM_X86
    static int cached = -1;
    if (cached < 0)  /* QMM_NO_AVX2=1 forces the portable path, so CI can test both */
        cached = !getenv("QMM_NO_AVX2") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return cached;
#else
    return 0;
#endif
}

/* 3. register-blocked AVX2 + FMA micro-kernel: 4 rows x 16 columns of C live in 8 ymm
 *    registers for the whole K loop, so each loaded B vector is used 4 times. */
#ifdef QMM_X86
__attribute__((target("avx2,fma")))
static void sgemm_avx2_impl(int M, int N, int K, const float *restrict A, const float *restrict B, float *restrict C) {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        int j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            for (int k = 0; k < K; k++) {
                const __m256 b0 = _mm256_loadu_ps(B + (size_t)k * N + j), b1 = _mm256_loadu_ps(B + (size_t)k * N + j + 8);
                __m256 a = _mm256_broadcast_ss(A + (size_t)(i + 0) * K + k);
                c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
                a = _mm256_broadcast_ss(A + (size_t)(i + 1) * K + k);
                c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
                a = _mm256_broadcast_ss(A + (size_t)(i + 2) * K + k);
                c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
                a = _mm256_broadcast_ss(A + (size_t)(i + 3) * K + k);
                c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
            }
            float *c = C + (size_t)i * N + j;
            _mm256_storeu_ps(c, c00); _mm256_storeu_ps(c + 8, c01); c += N;
            _mm256_storeu_ps(c, c10); _mm256_storeu_ps(c + 8, c11); c += N;
            _mm256_storeu_ps(c, c20); _mm256_storeu_ps(c + 8, c21); c += N;
            _mm256_storeu_ps(c, c30); _mm256_storeu_ps(c + 8, c31);
        }
        for (; j < N; j++)  /* column tail */
            for (int r = 0; r < 4; r++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += A[(size_t)(i + r) * K + k] * B[(size_t)k * N + j];
                C[(size_t)(i + r) * N + j] = acc;
            }
    }
    for (; i < M; i++)  /* row tail */
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = acc;
        }
}
#endif

void qmm_sgemm_avx2(int M, int N, int K, const float *A, const float *B, float *C) {
#ifdef QMM_X86
    if (qmm_has_avx2()) { sgemm_avx2_impl(M, N, K, A, B, C); return; }
#endif
    qmm_sgemm_tiled(M, N, K, A, B, C);
}

void qmm_sgemm(int M, int N, int K, const float *A, const float *B, float *C) {
    qmm_sgemm_avx2(M, N, K, A, B, C);
}
