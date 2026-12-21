import torch
import torch.nn as nn

from quant import QuantizedLinear, dequantize, quantize_int8


def test_round_trip_error_is_small():
    torch.manual_seed(0)
    w = torch.randn(8, 16) * torch.logspace(-2, 1, 8)[:, None]  # rows of very different size
    q, scale = quantize_int8(w)
    assert q.dtype == torch.int8 and q.shape == w.shape
    assert scale.shape == (8, 1), "use one scale per row"
    assert q.abs().max() <= 127
    assert ((dequantize(q, scale) - w).abs() <= scale / 2 + 1e-6).all()


def test_zero_row_does_not_give_nan():
    w = torch.zeros(2, 4)
    w[1] = 1.0
    q, scale = quantize_int8(w)
    torch.testing.assert_close(dequantize(q, scale), w)


@torch.no_grad()
def test_layer_is_close_and_keeps_no_float_weight():
    torch.manual_seed(0)
    lin = nn.Linear(64, 32)
    x = torch.randn(10, 64)
    qlin = QuantizedLinear(lin)
    torch.testing.assert_close(qlin(x), lin(x), atol=0.05, rtol=0.05)
    float_matrices = [t for t in list(qlin.parameters()) + list(qlin.buffers())
                      if t.is_floating_point() and t.shape == lin.weight.shape]
    assert not float_matrices
