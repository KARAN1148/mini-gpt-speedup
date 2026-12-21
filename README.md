# Making GPT-2 faster and smaller on a CPU

GPT-2 small implemented in PyTorch, then optimised with a KV cache and int8 weight quantization.

## Results (laptop CPU)

| Mode | Size (MB) | Perplexity | 32 tok/s | 128 tok/s | 256 tok/s |
| :--- | :--- | :--- | :--- | :--- | :--- |
| baseline | 498 | 28.16 | 7.6 | 3.7 | 3.1 |
| KV cache | 498 | 28.16 | 17.9 | 20.2 | 19.4 |
| int8 | 243 | 28.23 | 4.7 | 3.2 | 1.8 |
| int8 + KV cache | 243 | 28.23 | 5.8 | 5.6 | 5.7 |

## Why it works
- **KV cache:** Without a cache, keys and values for all earlier tokens are recomputed for every new token. With a cache, they are stored and only the new token is computed, making generation ~6x faster at 256 tokens (3.1 → 19.4 tok/s) with the same size and perplexity.
- **int8 quantization:** Storing weights as 1-byte integers instead of 4-byte floats cuts model size from 498 MB to 243 MB (~51% smaller) with almost identical perplexity (28.16 → 28.23). It runs slower on CPU because `QuantizedLinear` dequantizes the weights back to float on every forward pass.

## Run
    pip install -r requirements.txt
    python -m pytest
    python generate.py "Once upon a time" --cache
    python benchmark.py

## Status
- [x] Baseline GPT-2
- [x] KV cache
- [x] int8 quantization

## Limitations
CPU only, one prompt at a time, greedy decoding, small evaluation text.

## Credits
Starter code was written with AI. The KV cache and int8 quantization were added with step-by-step AI guidance.