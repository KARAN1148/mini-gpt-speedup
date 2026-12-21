# Making GPT-2 faster on a CPU with a KV cache

GPT-2 small implemented in PyTorch, then optimised and measured.

## Results (laptop CPU)

| Tokens generated | Baseline (tok/s) | KV cache (tok/s) | Speed-up |
|---|---|---|---|
| 32 | 12.6 | 18.5 | 1.5x |
| 128 | 5.4 | 18.2 | 3.4x |
| 256 | 2.9 | 17.6 | 6.1x |

Model size (498 MB) and perplexity (28.16) are the same with and without the cache.

## Why it works
Without a cache, keys and values for all earlier tokens are recomputed for every new token.
With a cache, they are stored and only the new token is computed, so the gain grows with length.

## Run
    pip install -r requirements.txt
    python -m pytest
    python generate.py "Once upon a time" --cache
    python benchmark.py

## Status
- [x] Baseline GPT-2
- [x] KV cache
- [ ] int8 quantization

## Limitations
CPU only, one prompt at a time, greedy decoding, small evaluation text.

## Credits
Starter code was written with AI. The KV cache was added with step-by-step AI guidance.