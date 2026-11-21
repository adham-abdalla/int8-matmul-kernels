/* Kernel tests: every optimized kernel against the naive reference over shapes chosen to
 * hit tile and vector edges (1, 3, 7, 8, 9, 15, 16, 17, 63, 65, 130...). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qmm.h"

static int checks, failures;
#define CHECK(c, ...)                                                       \
    do {                                                                    \
        checks++;                                                           \
        if (!(c)) { failures++; printf("FAIL %s:%d: ", __func__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
    } while (0)

static unsigned rng_state = 12345;
static float frand(void) { rng_state = rng_state * 1664525u + 1013904223u; return (float)(rng_state >> 8) / 16777216.0f * 2.0f - 1.0f; }
static int8_t irand(void) { rng_state = rng_state * 1664525u + 1013904223u; return (int8_t)((int)(rng_state >> 24) % 255 - 127); }

static const int SIZES[][3] = {{1, 1, 1}, {1, 8, 1}, {3, 5, 7}, {4, 16, 1}, {4, 16, 2}, {5, 17, 9}, {8, 8, 8},
                               {7, 15, 33}, {16, 16, 16}, {17, 31, 64}, {63, 65, 130}, {64, 256, 128}, {65, 257, 129}};

static void test_sgemm_kernels_match_naive(void) {
    for (size_t s = 0; s < sizeof SIZES / sizeof SIZES[0]; s++) {
        const int M = SIZES[s][0], N = SIZES[s][1], K = SIZES[s][2];
        float *A = malloc(sizeof(float) * M * K), *B = malloc(sizeof(float) * K * N);
        float *ref = malloc(sizeof(float) * M * N), *out = malloc(sizeof(float) * M * N);
        for (int i = 0; i < M * K; i++) A[i] = frand();
        for (int i = 0; i < K * N; i++) B[i] = frand();
        qmm_sgemm_naive(M, N, K, A, B, ref);
        void (*kernels[])(int, int, int, const float *, const float *, float *) = {qmm_sgemm_tiled, qmm_sgemm_avx2};
        const char *names[] = {"tiled", "avx2"};
        for (int kidx = 0; kidx < 2; kidx++) {
            memset(out, 0xFF, sizeof(float) * M * N);  /* garbage: kernels must overwrite every element */
            kernels[kidx](M, N, K, A, B, out);
            float worst = 0.0f;
            for (int i = 0; i < M * N; i++) worst = fmaxf(worst, fabsf(out[i] - ref[i]));
            /* summation order differs, so allow float rounding proportional to K */
            CHECK(worst <= 1e-5f * K + 1e-6f, "%s %dx%dx%d max err %g", names[kidx], M, N, K, worst);
        }
        free(A); free(B); free(ref); free(out);
    }
}

static void test_igemm_packed_is_bit_exact(void) {
    for (size_t s = 0; s < sizeof SIZES / sizeof SIZES[0]; s++) {
        const int M = SIZES[s][0], N = SIZES[s][1], K = SIZES[s][2];
        int8_t *A = malloc(M * K), *B = malloc(K * N);
        int32_t *ref = malloc(sizeof(int32_t) * M * N), *out = malloc(sizeof(int32_t) * M * N);
        int16_t *Bp = malloc(sizeof(int16_t) * qmm_pack_b_size(K, N));
        for (int i = 0; i < M * K; i++) A[i] = irand();
        for (int i = 0; i < K * N; i++) B[i] = irand();
        qmm_igemm_naive(M, N, K, A, B, ref);
        qmm_pack_b(K, N, B, Bp);
        memset(out, 0x7F, sizeof(int32_t) * M * N);
        qmm_igemm_packed(M, N, K, A, Bp, out);
        CHECK(!memcmp(out, ref, sizeof(int32_t) * M * N), "packed igemm differs at %dx%dx%d", M, N, K);
        free(A); free(B); free(ref); free(out); free(Bp);
    }
}

static void test_igemm_extremes_do_not_saturate(void) {
    /* all -127 x -127 over K=2048: 33 million, far past int16, still exact in int32 */
    const int M = 4, N = 8, K = 2048;
    int8_t *A = malloc(M * K), *B = malloc(K * N);
    memset(A, -127, M * K);
    memset(B, -127, K * N);
    int16_t *Bp = malloc(sizeof(int16_t) * qmm_pack_b_size(K, N));
    int32_t C[32];
    qmm_pack_b(K, N, B, Bp);
    qmm_igemm_packed(M, N, K, A, Bp, C);
    int ok = 1;
    for (int i = 0; i < M * N; i++) ok &= C[i] == 127 * 127 * K;
    CHECK(ok, "expected %d, got %d", 127 * 127 * K, C[0]);
    free(A); free(B); free(Bp);
}

static void test_quantize_rounds_half_to_even_and_clamps(void) {
    const float x[] = {127.0f, 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -127.0f, 0.49f};
    int8_t q[8];
    const float scale = qmm_quantize_tensor(8, x, q);
    CHECK(scale == 1.0f, "scale %g", scale);
    const int8_t expect[] = {127, 0, 2, 2, 0, -2, -127, 0};
    CHECK(!memcmp(q, expect, 8), "got %d %d %d %d %d %d %d %d", q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
    const float zeros[4] = {0};
    CHECK(qmm_quantize_tensor(4, zeros, q) == 1.0f && q[0] == 0, "all-zero tensor gets scale 1, not a divide by zero");
}

static void test_per_column_scales(void) {
    /* column 0 small values, column 1 large: per-column keeps column 0's resolution */
    const float W[] = {0.01f, 10.0f, -0.02f, -5.0f, 0.005f, 2.5f};
    int8_t q[6];
    float s[2];
    qmm_quantize_columns(3, 2, W, q, s);
    CHECK(fabsf(s[0] - 0.02f / 127) < 1e-9f && fabsf(s[1] - 10.0f / 127) < 1e-7f, "scales %g %g", s[0], s[1]);
    CHECK(q[0] == 64 && q[2] == -127 && q[1] == 127, "q %d %d %d", q[0], q[2], q[1]);
    float back[3];
    for (int k = 0; k < 3; k++) back[k] = q[k * 2] * s[0];
    CHECK(fabsf(back[0] - 0.01f) < 0.0002f, "column 0 round trip %g", back[0]);
}

static void test_linear_int8_close_to_float(void) {
    const int M = 32, N = 48, K = 256;
    float *X = malloc(sizeof(float) * M * K), *W = malloc(sizeof(float) * K * N), *bias = malloc(sizeof(float) * N);
    float *ref = malloc(sizeof(float) * M * N), *Y = malloc(sizeof(float) * M * N), *ws = malloc(sizeof(float) * N);
    int8_t *Wq = malloc(K * N), *xq = malloc(M * K);
    int16_t *Wp = malloc(sizeof(int16_t) * qmm_pack_b_size(K, N));
    int32_t *acc = malloc(sizeof(int32_t) * M * N);
    for (int i = 0; i < M * K; i++) X[i] = frand();
    for (int i = 0; i < K * N; i++) W[i] = frand() * 0.1f;
    for (int j = 0; j < N; j++) bias[j] = frand();
    qmm_sgemm_naive(M, N, K, X, W, ref);
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) ref[i * N + j] += bias[j];
    qmm_quantize_columns(K, N, W, Wq, ws);
    qmm_pack_b(K, N, Wq, Wp);
    qmm_linear_int8(M, N, K, X, Wp, ws, bias, Y, xq, acc);
    double num = 0, den = 0;
    for (int i = 0; i < M * N; i++) { num += (Y[i] - ref[i]) * (Y[i] - ref[i]); den += ref[i] * ref[i]; }
    const double rel = sqrt(num / den);
    CHECK(rel < 0.02, "relative RMS error %.4f", rel);
    free(X); free(W); free(bias); free(ref); free(Y); free(ws); free(Wq); free(xq); free(Wp); free(acc);
}

int main(void) {
    printf("AVX2 path: %s\n", qmm_has_avx2() ? "yes" : "no (portable fallback)");
    test_sgemm_kernels_match_naive();
    test_igemm_packed_is_bit_exact();
    test_igemm_extremes_do_not_saturate();
    test_quantize_rounds_half_to_even_and_clamps();
    test_per_column_scales();
    test_linear_int8_close_to_float();
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
