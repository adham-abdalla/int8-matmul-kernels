# int8-matmul-kernels

[![CI](https://github.com/adham-abdalla/int8-matmul-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/adham-abdalla/int8-matmul-kernels/actions/workflows/ci.yml)
![C11](https://img.shields.io/badge/C-C11-00599C)
![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%2B%20portable-6f42c1)
![PyTorch](https://img.shields.io/badge/parity-PyTorch-EE4C2C)

Matrix-multiply kernels in C, from a textbook loop to a register-blocked AVX2 micro-kernel, plus **int8 quantized inference**: symmetric per-channel quantization, packed int8 weights, exact int32 accumulation, and a study of what int8 costs in accuracy.

![Terminal output: kernel tests, GEMM throughput and int8 accuracy study](docs/img/demo.webp)
<sub>Real output on Linux x86-64 with AVX2: kernel tests, throughput by matrix size, and the int8 vs fp32 accuracy study on a small digits classifier.</sub>

## Results

GEMM throughput, square N x N, single thread (Intel Xeon @ 2.10 GHz, AVX2 path; CI prints the same table for its runner):

| N | naive f32 | tiled f32 | AVX2 f32 | int8 packed | int8 vs naive |
|---|---|---|---|---|---|
| 128 | 2.1 GFLOP/s | 18.3 | 81.3 | 102.7 GOP/s | 48x |
| 512 | 1.7 GFLOP/s | 17.3 | 68.0 | 113.3 GOP/s | 68x |
| 1024 | 0.5 GFLOP/s | 15.4 | 30.0 | 51.0 GOP/s | 105x |

int8 inference on a 64-128-64-10 MLP (scikit-learn digits, 540 test images), from `python/study.py`:

| Variant | Accuracy | Same prediction as fp32 | Logit rel. error | Weights |
|---|---|---|---|---|
| fp32 reference | 97.78% | 100% | 0 | 66.5 KB |
| int8 per-tensor weights | 97.59% | 99.81% | 0.0093 | 17.4 KB |
| int8 per-channel weights | 97.59% | 99.81% | 0.0076 | 17.4 KB |

3.8x smaller weights for one prediction changed out of 540. Per-channel scales matter most when one channel has much larger weights than the rest:

| Largest channel vs the rest | SQNR per-tensor | SQNR per-channel |
|---|---|---|
| 1x | 40.0 dB | 43.0 dB |
| 10x | 26.0 dB | 43.4 dB |
| 50x | 19.6 dB | 43.7 dB |

At this model's tiny layer sizes the end-to-end latency is dominated by Python call overhead and NumPy's multi-threaded BLAS is faster; the GEMM table above is the kernel-level comparison. Full table in [docs/RESULTS.md](docs/RESULTS.md).

## What's in it

| File | |
|---|---|
| `src/sgemm.c` | naive, cache-tiled (i-k-j), and AVX2 + FMA 4 x 16 register-blocked float kernels, with runtime CPU dispatch |
| `src/igemm.c` | int8 GEMM with **packed weights**: K pairs interleaved as int16 so one `vpmaddwd` does 8 columns x 2 k-steps, bit-exact with the naive kernel |
| `src/quant.c` | symmetric int8 quantization per tensor / per channel, round-half-to-even, requantization, a one-call dynamic int8 linear layer |
| `python/qmm.py` | NumPy front end (ctypes) and a `QuantLinear` layer |
| `python/study.py` | accuracy and size study, outlier-channel experiment |
| `docs/KERNELS.md` | design notes: tiling, register blocking, why `vpmaddwd` over `vpmaddubsw`, the packing layout, bugs found |

The library is built **without** `-mavx2`; AVX2 functions are compiled with `__attribute__((target(...)))` and chosen at run time, so the same binary runs on any x86-64 CPU and on ARM.

## Testing

| Where | What |
|---|---|
| `tests/test_kernels.c` | 47 checks: each fast kernel against the naive one on shapes that hit every tile and vector tail; int8 exact; overflow case; rounding ties; per-channel scales; int8 linear error < 2% |
| CI matrix | gcc and clang, ASan + UBSan, both the AVX2 path and the portable path (`QMM_NO_AVX2=1`), plus a native **arm64** runner |
| `tests/test_python.py` | NumPy references, non-contiguous inputs, accuracy budget (< 1 point drop) |
| `tests/test_torch_parity.py` | int8 values identical to `torch.quantize_per_tensor` / `quantize_per_channel`; GEMM and int8 linear layer match PyTorch |

## Build and run

```bash
make test          # C tests, AVX2 and portable paths
make bench         # throughput table
pip install numpy scikit-learn pytest && make python-test
python python/study.py
```

## License

MIT
