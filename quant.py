"""int8 weight quantization. The two core functions and the layer are yours to write."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_int8(w):
    """Symmetric, per-row quantization of a 2D float weight matrix.

    Returns (q, scale):
      q     int8, same shape as w, values in [-127, 127]
      scale float32, shape (rows, 1), so that w is close to q * scale
    """
    # TODO 3: find the largest absolute value in each row, turn it into a scale,
    # then divide, round and clamp. Think about a row that is all zeros.
    raise NotImplementedError("quantize_int8 not written yet")


def dequantize(q, scale):
    # TODO 4
    raise NotImplementedError("dequantize not written yet")


class QuantizedLinear(nn.Module):
    """A replacement for nn.Linear that stores its weight as int8."""

    def __init__(self, linear):
        super().__init__()
        # TODO 5: quantize linear.weight and save q, scale and bias with
        # self.register_buffer(...). Do not keep the float weight.
        raise NotImplementedError("QuantizedLinear not written yet")

    def forward(self, x):
        # TODO 6: rebuild the float weight and apply F.linear
        raise NotImplementedError


def quantize_model(model):
    """Replace every nn.Linear inside the model, in place."""
    for name, child in model.named_children():
        if isinstance(child, nn.Linear):
            setattr(model, name, QuantizedLinear(child))
        else:
            quantize_model(child)
    return model
