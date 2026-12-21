import pytest
import torch

from test_model import tiny


@torch.no_grad()
@pytest.mark.parametrize("step", [1, 3])
def test_cached_equals_full(step):
    """Feeding tokens piece by piece must give the same output as all at once."""
    model, _ = tiny()
    idx = torch.randint(0, 100, (2, 20))
    full = model(idx)[0]

    logits, past = model(idx[:, :5], use_cache=True)
    pieces = [logits]
    for i in range(5, 20, step):
        logits, past = model(idx[:, i : i + step], past, use_cache=True)
        pieces.append(logits)
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, atol=1e-4, rtol=1e-4)
