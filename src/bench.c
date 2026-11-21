#define _POSIX_C_SOURCE 199309L
/* Throughput of each kernel on square matrices. Prints a markdown table.
 *   bench [max_n]      (default 1024) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "qmm.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* run fn until at least 0.25 s has passed; return best time of one call */
#define TIME(best, call)                                         \
    do {                                                         \
        best = 1e30;                                             \
        double start = now(), t0;                                \
        do { t0 = now(); call; double dt = now() - t0;           \
             if (dt < best) best = dt; } while (now() - start < 0.25); \
    } while (0)

int main(int argc, char **argv) {
    const int max_n = argc > 1 ? atoi(argv[1]) : 1024;
    printf("AVX2: %s\n\n", qmm_has_avx2() ? "yes" : "no");
    printf("| N | naive f32 | tiled f32 | AVX2 f32 | int8 packed | int8 vs naive |\n|---|---|---|---|---|---|\n");
    for (int n = 64; n <= max_n; n *= 2) {
        float *A = malloc(sizeof(float) * n * n), *B = malloc(sizeof(float) * n * n), *C = malloc(sizeof(float) * n * n);
        int8_t *Aq = malloc((size_t)n * n), *Bq = malloc((size_t)n * n);
        int16_t *Bp = malloc(sizeof(int16_t) * qmm_pack_b_size(n, n));
        int32_t *Ci = malloc(sizeof(int32_t) * n * n);
        for (int i = 0; i < n * n; i++) { A[i] = (float)(i % 17) / 17.0f; B[i] = (float)(i % 13) / 13.0f; Aq[i] = (int8_t)(i % 255 - 127); Bq[i] = (int8_t)(i % 251 - 125); }
        qmm_pack_b(n, n, Bq, Bp);
        const double ops = 2.0 * n * n * n;
        double t_naive, t_tiled, t_avx, t_i8;
        TIME(t_naive, qmm_sgemm_naive(n, n, n, A, B, C));
        TIME(t_tiled, qmm_sgemm_tiled(n, n, n, A, B, C));
        TIME(t_avx, qmm_sgemm_avx2(n, n, n, A, B, C));
        TIME(t_i8, qmm_igemm_packed(n, n, n, Aq, Bp, Ci));
        printf("| %d | %.2f GFLOP/s | %.2f | %.2f | %.2f GOP/s | %.1fx |\n", n, ops / t_naive * 1e-9, ops / t_tiled * 1e-9,
               ops / t_avx * 1e-9, ops / t_i8 * 1e-9, t_naive / t_i8);
        free(A); free(B); free(C); free(Aq); free(Bq); free(Bp); free(Ci);
    }
    return 0;
}
