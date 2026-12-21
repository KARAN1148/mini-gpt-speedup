"""Generate text:  python generate.py "Once upon a time" [--cache] [--int8]"""
import argparse

import torch

from model import load_gpt2
from quant import quantize_model


@torch.no_grad()
def generate(model, idx, max_new_tokens, use_cache=False):
    """Greedy decoding: always pick the most likely next token."""
    if idx.size(1) + max_new_tokens > model.n_positions:
        raise ValueError("prompt plus new tokens is longer than the model supports")
    past, feed = None, idx
    for _ in range(max_new_tokens):
        logits, past = model(feed, past, use_cache)
        nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        # with a cache we only need to feed the newest token
        feed = nxt if use_cache else idx
    return idx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--tokens", type=int, default=50)
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--int8", action="store_true")
    args = ap.parse_args()

    model, tok = load_gpt2()
    if args.int8:
        quantize_model(model)
    ids = tok(args.prompt, return_tensors="pt").input_ids
    print(tok.decode(generate(model, ids, args.tokens, args.cache)[0]))
