# Making GPT-2 faster and smaller on a CPU

GPT-2 small written from scratch in PyTorch, then optimised step by step.
Every change is measured for speed, size and quality.

## Status
- [x] Baseline GPT-2, checked against Hugging Face
- [ ] KV cache
- [ ] int8 weight quantization
- [ ] Results and analysis

## Run
    pip install -r requirements.txt
    python -m pytest
    python generate.py "Once upon a time"
    python benchmark.py

## Results
_Paste the table from `results.md` here, with your machine details._

## What I learned
_In your own words: why does the KV cache help more for longer outputs?
What did int8 change, and what did it not change?_

## Limitations
- Greedy decoding, batch size 1 in the benchmark, CPU only
- Perplexity is measured on a very small text, so treat small differences with caution
- int8 weights are converted back to float before multiplying, so this saves
  stored size; do not expect it to be faster

## Credits
Baseline, tests and benchmark started from an AI-written starter.
KV cache and quantization: _your name, once you have written them_.
