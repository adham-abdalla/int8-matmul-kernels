"""Python-level checks of the shared library against NumPy references."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import qmm  # noqa: E402
import study  # noqa: E402

rng = np.random.default_rng(0)


@pytest.mark.parametrize("kernel", ["naive", "tiled", "avx2", "auto"])
@pytest.mark.parametrize("m,n,k", [(1, 1, 1), (5, 17, 9), (64, 96, 200), (130, 33, 257)])
def test_sgemm_matches_numpy(kernel, m, n, k):
    a, b = rng.standard_normal((m, k), np.float32), rng.standard_normal((k, n), np.float32)
    np.testing.assert_allclose(qmm.sgemm(a, b, kernel), a @ b, rtol=1e-4, atol=1e-4 * np.sqrt(k))


def test_non_contiguous_input_is_handled():
    a = rng.standard_normal((40, 30), np.float32)
    b = rng.standard_normal((50, 40), np.float32).T          # a transposed view
    np.testing.assert_allclose(qmm.sgemm(a.T, b), a.T @ b, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("m,n,k", [(1, 1, 1), (3, 9, 7), (33, 65, 129), (128, 200, 300)])
def test_igemm_exact(m, n, k):
    a = rng.integers(-127, 128, (m, k), dtype=np.int8)
    b = rng.integers(-127, 128, (k, n), dtype=np.int8)
    np.testing.assert_array_equal(qmm.igemm(a, b), a.astype(np.int64) @ b.astype(np.int64))


def test_quantize_matches_numpy_reference():
    x = rng.standard_normal(10_000).astype(np.float32) * 3
    q, scale = qmm.quantize_tensor(x)
    assert scale == pytest.approx(np.abs(x).max() / 127)
    expected = np.clip(np.rint(x / np.float32(scale)), -127, 127).astype(np.int8)   # rint = half to even
    assert np.mean(q == expected) > 0.999   # x/scale vs x*(1/scale) may differ in the last ulp at .5 ties
    assert np.abs(q.astype(int) - expected.astype(int)).max() <= 1


def test_quant_linear_close_to_float():
    x = rng.standard_normal((64, 256)).astype(np.float32)
    w = (rng.standard_normal((256, 128)) * 0.05).astype(np.float32)
    bias = rng.standard_normal(128).astype(np.float32)
    ref = x @ w + bias
    for per_channel in (False, True):
        y = qmm.QuantLinear(w, bias, per_channel=per_channel)(x)
        assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < 0.02


def test_per_channel_wins_with_outlier_channel():
    w = (rng.standard_normal((128, 64)) * 0.05).astype(np.float32)
    w[:, 3] *= 40
    q, s = qmm.quantize_tensor(w)
    qc, sc = qmm.quantize_columns(w)
    assert study.sqnr_db(w, qc * sc) > study.sqnr_db(w, q.astype(np.float32) * s) + 15


def test_int8_model_keeps_accuracy():
    layers, xte, yte = study.train()
    rows = {r["variant"]: r for r in study.run(layers, xte, yte)}
    fp32 = rows["fp32 NumPy (reference)"]["accuracy"]
    assert fp32 > 0.95
    for name in ("int8 per-tensor weights", "int8 per-channel weights"):
        assert fp32 - rows[name]["accuracy"] < 0.01, name
        assert rows[name]["agree"] > 0.98
        assert rows[name]["weights_kb"] < rows["fp32 NumPy (reference)"]["weights_kb"] / 3.5
