"""Small causal transformer (~0.4M parameters at width 128, 2 layers)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tasks


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        assert d % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, d, mult=4):
        super().__init__()
        self.fc = nn.Linear(d, mult * d)
        self.proj = nn.Linear(mult * d, d)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        if getattr(self, 'attn_only', False):
            return x
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, n_layer=2, d=128, n_head=4, vocab=tasks.N_TOK, max_len=tasks.TOTAL_LEN):
        super().__init__()
        self.n_layer, self.d, self.n_head = n_layer, d, n_head
        self.attn_only = False  # diagnostic: drop every MLP at inference time
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith('proj.weight') or name.endswith('proj.bias'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)[None]
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def greedy(self, prompt, n_new):
        """Autoregressive greedy decoding. prompt: (B, T0) long. Returns (B, n_new)."""
        seq = prompt
        outs = []
        for _ in range(n_new):
            logits = self(seq)[:, -1]
            nxt = logits.argmax(dim=-1, keepdim=True)
            outs.append(nxt)
            seq = torch.cat([seq, nxt], dim=1)
        return torch.cat(outs, dim=1)


def build_model(cfg):
    return TinyGPT(n_layer=cfg.get('n_layer', 2), d=cfg.get('d', 128),
                   n_head=cfg.get('n_head', 4), max_len=tasks.TOTAL_LEN)