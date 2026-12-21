"""int8 weight quantization."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_int8(w):
    # Step 1: biggest size in each row
    biggest = w.abs().amax(dim=1, keepdim=True)
    # Step 2: scale (use 1 for an all-zero row, to avoid dividing by 0)
    scale = biggest / 127
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    # Step 3: DIVIDE to store
    q = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize(q, scale):
    # MULTIPLY to get the weights back
    return q.float() * scale


class QuantizedLinear(nn.Module):
    """A replacement for nn.Linear that stores its weight as int8."""

    def __init__(self, linear):
        super().__init__()
        # store: keep only the small int8 numbers and the scales
        q, scale = quantize_int8(linear.weight.detach())
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", linear.bias.detach().clone())

    def forward(self, x):
        # use: get the weights back, then do the normal calculation
        return F.linear(x, dequantize(self.q, self.scale), self.bias)


def quantize_model(model):
    """Replace every nn.Linear inside the model, in place."""
    for name, child in model.named_children():
        if isinstance(child, nn.Linear):
            setattr(model, name, QuantizedLinear(child))
        else:
            quantize_model(child)
    return model