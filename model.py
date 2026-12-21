"""GPT-2 written from scratch. The baseline works; the KV cache is yours to write."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x, past=None, use_cache=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, C // heads)
        q, k, v = (t.view(B, T, self.n_head, -1).transpose(1, 2) for t in (q, k, v))

        if use_cache:
            # TODO 1 (KV cache)
            #   a. If `past` is not None, it holds (old_k, old_v). Join them with
            #      the new k and v along the time dimension.
            #   b. Return the joined (k, v) as the new cache.
            #   c. Fix the mask below: q has T positions, but k now has more.
            if past is not None:
                old_k, old_v = past
                k = torch.cat([old_k, k], dim=2)
                v = torch.cat([old_v, v], dim=2)
        att = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        mask = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device).tril(k.size(2) - T)
        att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(y), (k, v)
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = Attention(n_embd, n_head)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.out = nn.Linear(4 * n_embd, n_embd)

    def forward(self, x, past=None, use_cache=False):
        a, present = self.attn(self.ln_1(x), past, use_cache)
        x = x + a
        x = x + self.out(F.gelu(self.fc(self.ln_2(x)), approximate="tanh"))
        return x, present


class GPT(nn.Module):
    def __init__(self, vocab_size=50257, n_positions=1024, n_embd=768, n_layer=12, n_head=12):
        super().__init__()
        self.n_positions = n_positions
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(n_positions, n_embd)
        self.blocks = nn.ModuleList(Block(n_embd, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)

    def forward(self, idx, past=None, use_cache=False):
        """idx: (batch, time) token ids. Returns (logits, cache)."""
        pos = torch.arange(idx.size(1), device=idx.device) + (0 if past is None else past[0][0].size(2))
        x = self.wte(idx) + self.wpe(pos)

        cache = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, None if past is None else past[i], use_cache)
            cache.append(present)

        # GPT-2 reuses the token embedding matrix as the output layer
        logits = F.linear(self.ln_f(x), self.wte.weight)
        return logits, cache if use_cache else None

def from_hf(hf):
    """Copy the weights of a Hugging Face GPT2LMHeadModel into our model."""
    c = hf.config
    model = GPT(c.vocab_size, c.n_positions, c.n_embd, c.n_layer, c.n_head)
    src = hf.transformer

    def copy(dst, s, transpose=False):
        # Hugging Face stores these layers as Conv1D, so weights are transposed
        with torch.no_grad():
            dst.weight.copy_(s.weight.t() if transpose else s.weight)
            if getattr(dst, "bias", None) is not None:
                dst.bias.copy_(s.bias)

    copy(model.wte, src.wte)
    copy(model.wpe, src.wpe)
    copy(model.ln_f, src.ln_f)
    for ours, theirs in zip(model.blocks, src.h):
        copy(ours.ln_1, theirs.ln_1)
        copy(ours.ln_2, theirs.ln_2)
        copy(ours.attn.qkv, theirs.attn.c_attn, True)
        copy(ours.attn.proj, theirs.attn.c_proj, True)
        copy(ours.fc, theirs.mlp.c_fc, True)
        copy(ours.out, theirs.mlp.c_proj, True)
    return model.eval()


def load_gpt2():
    """Download GPT-2 small (about 500 MB the first time) and its tokenizer."""
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    return from_hf(GPT2LMHeadModel.from_pretrained("gpt2")), GPT2TokenizerFast.from_pretrained("gpt2")
