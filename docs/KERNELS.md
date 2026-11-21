# Kernel design notes

## float32: three steps

| Kernel | Idea | Why it is faster |
|---|---|---|
| `naive` | i-j-k triple loop | baseline; the inner loop strides down a column of B, one cache line per multiply |
| `tiled` | i-k-j order inside 64 x 128 x 256 blocks | B and C are read along rows (unit stride, auto-vectorizable), and a block of B is reused across 64 rows of A while it is still in cache |
| `avx2` | 4 x 16 register-blocked micro-kernel with FMA | 8 ymm accumulators stay in registers for the whole K loop; each B vector load feeds 4 FMAs, each A broadcast feeds 2 |

The micro-kernel is the same idea accelerators are built around: keep a tile of the output stationary next to the math units and stream the operands through it.

## int8: packing for the instruction you have

AVX2 has no int8 x int8 multiply. The options:

| Instruction | Operands | Problem |
|---|---|---|
| `vpmaddubsw` | **u8** x s8 → s16, pairs added | needs unsigned activations (zero-point shift) and the pair sum **saturates** at 32767 (2 x 255 x 127 can overflow) |
| `vpmaddwd` | s16 x s16 → s32, pairs added | exact; needs int16 inputs |
| AVX-VNNI `vpdpbusd` | u8 x s8 → s32, 4-way | not on every x86 CPU, still u8 x s8 |

This library uses **`vpmaddwd`** so the result is bit-exact with the naive kernel for any symmetric int8 input. The cost (int16 storage) is paid once, by **packing the weights**:

```
B (K x N, int8, row-major)                     packed (int16)
k=0: b00 b01 b02 ... b07 | b08 ...             kp=0: b00 b10 | b01 b11 | b02 b12 | ... | b07 b17  | b08 b18 ...
k=1: b10 b11 b12 ... b17 | b18 ...      ─►     kp=1: b20 b30 | b21 b31 | ...
k=2: ...                                       (N padded to a multiple of 8, odd K padded with a zero row)
```

Activation pairs `(a[i,2kp], a[i,2kp+1])` are packed into one int32 per row, so one `vpbroadcastd` + one `vpmaddwd` computes `a0*b(2kp,j) + a1*b(2kp+1,j)` for 8 columns. The micro-kernel holds a 4 x 16 block of int32 accumulators (8 registers).

Weights are static at inference, so packing happens once at load time (`QuantLinear.__init__`), not per call. Activations are quantized per batch (dynamic quantization) because their range is not known in advance.

## Quantization scheme

- Symmetric, zero point 0, range [-127, 127] (not -128: keeps the grid symmetric and negation safe).
- Weights per **output channel** (one scale per column of W), activations per tensor.
- Round half to even, same as PyTorch; `tests/test_torch_parity.py` checks our int8 values against `torch.quantize_per_tensor` / `quantize_per_channel`.
- Output: `y = acc_int32 * (s_x * s_w[j]) + bias[j]`.

`python/study.py` shows why per-channel matters: with one channel 50x larger than the rest, per-tensor SQNR falls to ~20 dB while per-channel stays at ~44 dB.

## Bugs found while building this

| Symptom | Cause | Fix |
|---|---|---|
| First int8 kernel slower than the float AVX2 kernel (37 vs 73 GOP/s) | the activation pair was rebuilt from two int8 loads, sign-extends and a shift inside the hot loop, for every row and every k step | repack A once per call into int32 pairs; widen the micro-kernel to 4 x 16; now ~1.7x the float kernel at N = 1024 |
| `inlining failed ... target specific option mismatch` | helper using AVX2 intrinsics was not itself marked `target("avx2")` | mark every helper that touches `__m256i`; the library is still built without `-mavx2` so it runs on any x86-64 |

## Testing

- C (`tests/test_kernels.c`): every optimized kernel against the naive one on 13 shapes chosen to hit tile and vector tails; int8 must match exactly; saturation case (-127 x -127 over K = 2048); rounding ties; per-column scales; end-to-end int8 linear error < 2%. Run twice in CI: AVX2 path and `QMM_NO_AVX2=1` portable path, under ASan + UBSan, with gcc and clang, plus natively on arm64.
- Python (`tests/test_python.py`): NumPy references, non-contiguous inputs, accuracy budget on the MLP.
- PyTorch parity (`tests/test_torch_parity.py`, CI installs CPU PyTorch).
