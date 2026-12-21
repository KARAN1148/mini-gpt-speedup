import torch
from transformers import GPT2Config, GPT2LMHeadModel

from model import from_hf


def tiny():
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=100, n_positions=64, n_embd=32, n_layer=2, n_head=4)
    hf = GPT2LMHeadModel(cfg).eval()
    return from_hf(hf), hf


@torch.no_grad()
def test_matches_hugging_face():
    ours, hf = tiny()
    idx = torch.randint(0, 100, (2, 20))
    torch.testing.assert_close(ours(idx)[0], hf(idx).logits, atol=1e-4, rtol=1e-4)
