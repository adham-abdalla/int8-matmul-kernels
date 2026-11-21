"""NumPy front end for libqmm (ctypes). Arrays are made C-contiguous with the right dtype
before the call, so the C side can trust its row-major layout."""
import ctypes
import os
from pathlib import Path

import numpy as np

_LIB_PATH = os.environ.get("QMM_LIB") or str(Path(__file__).resolve().parent.parent / "build" / "libqmm.so")
lib = ctypes.CDLL(_LIB_PATH)

_f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_i8 = np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS")
_i16 = np.ctypeslib.ndpointer(np.int16, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_int = ctypes.c_int

for name in ("qmm_sgemm_naive", "qmm_sgemm_tiled", "qmm_sgemm_avx2", "qmm_sgemm"):
    getattr(lib, name).argtypes = [_int, _int, _int, _f32, _f32, _f32]
lib.qmm_igemm_naive.argtypes = [_int, _int, _int, _i8, _i8, _i32]
lib.qmm_pack_b_size.argtypes, lib.qmm_pack_b_size.restype = [_int, _int], ctypes.c_size_t
lib.qmm_pack_b.argtypes = [_int, _int, _i8, _i16]
lib.qmm_igemm_packed.argtypes = [_int, _int, _int, _i8, _i16, _i32]
lib.qmm_quantize_tensor.argtypes, lib.qmm_quantize_tensor.restype = [_int, _f32, _i8], ctypes.c_float
lib.qmm_quantize_columns.argtypes = [_int, _int, _f32, _i8, _f32]
lib.qmm_linear_int8.argtypes = [_int, _int, _int, _f32, _i16, _f32, ctypes.c_void_p, _f32, _i8, _i32]
lib.qmm_has_avx2.restype = _int


def _c(a, dtype):
    return np.ascontiguousarray(a, dtype=dtype)


def sgemm(a, b, kernel="auto"):
    a, b = _c(a, np.float32), _c(b, np.float32)
    (m, k), (k2, n) = a.shape, b.shape
    assert k == k2, "inner dimensions differ"
    out = np.empty((m, n), np.float32)
    fn = {"auto": lib.qmm_sgemm, "naive": lib.qmm_sgemm_naive, "tiled": lib.qmm_sgemm_tiled, "avx2": lib.qmm_sgemm_avx2}[kernel]
    fn(m, n, k, a, b, out)
    return out


def quantize_tensor(x):
    x = _c(x, np.float32)
    q = np.empty(x.shape, np.int8)
    scale = lib.qmm_quantize_tensor(x.size, x.reshape(-1), q.reshape(-1))
    return q, float(scale)


def quantize_columns(w):
    w = _c(w, np.float32)
    k, n = w.shape
    q, scales = np.empty((k, n), np.int8), np.empty(n, np.float32)
    lib.qmm_quantize_columns(k, n, w, q, scales)
    return q, scales


def igemm(a_q, b_q):
    a_q, b_q = _c(a_q, np.int8), _c(b_q, np.int8)
    (m, k), (_, n) = a_q.shape, b_q.shape
    packed = np.empty(lib.qmm_pack_b_size(k, n), np.int16)
    lib.qmm_pack_b(k, n, b_q, packed)
    out = np.empty((m, n), np.int32)
    lib.qmm_igemm_packed(m, n, k, a_q, packed, out)
    return out


class QuantLinear:
    """y = x @ W + b with int8 weights (per-tensor or per-output-channel scales) packed once,
    and activations quantized per batch at run time (dynamic quantization)."""

    def __init__(self, weight, bias=None, per_channel=True):
        self.k, self.n = weight.shape
        if per_channel:
            q, scales = quantize_columns(weight)
        else:
            q, s = quantize_tensor(weight)
            scales = np.full(self.n, s, np.float32)
        self.scales = scales
        self.packed = np.empty(lib.qmm_pack_b_size(self.k, self.n), np.int16)
        lib.qmm_pack_b(self.k, self.n, _c(q, np.int8), self.packed)
        self.bias = None if bias is None else _c(bias, np.float32)
        self.weight_bytes = q.nbytes + scales.nbytes

    def __call__(self, x):
        x = _c(x, np.float32)
        m = x.shape[0]
        y = np.empty((m, self.n), np.float32)
        lib.qmm_linear_int8(m, self.n, self.k, x, self.packed, self.scales,
                            None if self.bias is None else self.bias.ctypes.data, y,
                            np.empty(m * self.k, np.int8), np.empty(m * self.n, np.int32))
        return y


def has_avx2():
    return bool(lib.qmm_has_avx2())
