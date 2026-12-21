"""Measure speed, size and quality:  python benchmark.py"""
import math
import platform
import statistics
import time

import torch
import torch.nn.functional as F

from generate import generate
from model import load_gpt2
from quant import quantize_model

PROMPT = "The history of computing is"
LENGTHS = [32, 128, 256]
REPEATS = 3


def size_mb(model):
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors) / 1e6


@torch.no_grad()
def perplexity(model, ids):
    """Lower is better. Scored in chunks on a held-out text."""
    total, count = 0.0, 0
    for chunk in ids.split(256, dim=1):
        if chunk.size(1) < 2:
            continue
        logits, _ = model(chunk)
        total += F.cross_entropy(logits[0, :-1], chunk[0, 1:], reduction="sum").item()
        count += chunk.size(1) - 1
    return math.exp(total / count)


def tokens_per_second(model, ids, n, use_cache):
    generate(model, ids, 2, use_cache)  # warm-up
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        generate(model, ids, n, use_cache)
        times.append(time.perf_counter() - start)
    return n / statistics.median(times)


def main():
    torch.manual_seed(0)
    model, tok = load_gpt2()
    prompt = tok(PROMPT, return_tensors="pt").input_ids
    with open("eval.txt", encoding="utf-8") as f:
        text = tok(f.read(), return_tensors="pt").input_ids

    header = "| Setup | Size (MB) | Perplexity | " + " | ".join(f"tok/s @{n}" for n in LENGTHS) + " |"
    lines = [
        f"CPU: {platform.processor() or platform.machine()}, {torch.get_num_threads()} threads, PyTorch {torch.__version__}",
        "",
        header,
        "|" + "---|" * (3 + len(LENGTHS)),
    ]

    for name, int8, cache in [
        ("baseline", False, False),
        ("KV cache", False, True),
        ("int8", True, False),
        ("int8 + KV cache", True, True),
    ]:
        try:
            if int8:
                model, _ = load_gpt2()
                quantize_model(model)
            speeds = [f"{tokens_per_second(model, prompt, n, cache):.1f}" for n in LENGTHS]
            row = f"| {name} | {size_mb(model):.0f} | {perplexity(model, text):.2f} | " + " | ".join(speeds) + " |"
        except NotImplementedError as e:
            row = f"| {name} | {e} |" + " |" * (1 + len(LENGTHS))
        print(row, flush=True)
        lines.append(row)

    with open("results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved results.md")


if __name__ == "__main__":
    main()
