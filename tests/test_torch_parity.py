"""Cross-check against PyTorch (installed in CI, optional locally): same quantization grid,
same rounding, same GEMM results."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import qmm  # noqa: E402

rng = np.random.default_rng(42)


def test_per_tensor_quantization_matches_torch():
    x = rng.standard_normal((64, 300)).astype(np.float32)
    q, scale = qmm.quantize_tensor(x)
    tq = torch.quantize_per_tensor(torch.from_numpy(x), scale, 0, torch.qint8).int_repr().numpy()
    assert np.mean(q == tq) > 0.999 and np.abs(q.astype(int) - tq).max() <= 1


def test_per_channel_quantization_matches_torch():
    w = (rng.standard_normal((200, 48)) * 0.1).astype(np.float32)
    w[:, 7] *= 30
    q, scales = qmm.quantize_columns(w)
    tq = torch.quantize_per_channel(torch.from_numpy(w), torch.from_numpy(scales.astype(np.float64)),
                                    torch.zeros(48, dtype=torch.long), 1, torch.qint8).int_repr().numpy()
    assert np.mean(q == tq) > 0.999 and np.abs(q.astype(int) - tq).max() <= 1


@pytest.mark.parametrize("m,n,k", [(7, 9, 11), (128, 256, 512)])
def test_sgemm_matches_torch(m, n, k):
    a, b = rng.standard_normal((m, k), np.float32), rng.standard_normal((k, n), np.float32)
    ref = torch.matmul(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    np.testing.assert_allclose(qmm.sgemm(a, b), ref, rtol=1e-4, atol=1e-3)


def test_int8_linear_matches_torch_reference():
    """Same dynamic scheme written with torch ops: quantize x per tensor, W per channel,
    integer GEMM (exact in float64), rescale. Must agree to float rounding."""
    x = rng.standard_normal((32, 128)).astype(np.float32)
    w = (rng.standard_normal((128, 64)) * 0.05).astype(np.float32)
    b = rng.standard_normal(64).astype(np.float32)
    y = qmm.QuantLinear(w, b, per_channel=True)(x)

    tx, tw = torch.from_numpy(x), torch.from_numpy(w)
    sx = float(tx.abs().max() / 127)
    sw = (tw.abs().amax(dim=0) / 127).double()
    xq = torch.quantize_per_tensor(tx, sx, 0, torch.qint8).int_repr().double()
    wq = torch.quantize_per_channel(tw, sw, torch.zeros(64, dtype=torch.long), 1, torch.qint8).int_repr().double()
    ref = ((xq @ wq) * sx * sw + torch.from_numpy(b).double()).float().numpy()
    np.testing.assert_allclose(y, ref, rtol=1e-3, atol=1e-3)
