"""TabTransformer (Huang et al., 2020, arXiv:2012.06678), written from scratch in PyTorch.

Shapes (model spec §1):
    x_cat (B, m) int64   -> column embedding [E_j(x) ‖ c_j]          (B, m, d)
    N × pre-norm encoder layer (MHSA over the m COLUMNS of one row)  (B, m, d)
    flatten ‖ LayerNorm(x_num)                                       (B, m·d + c)
    MLP head                                                          (B,) logit

`use_transformer=False` gives the V0 ablation: identical embeddings, head, data and seeds —
the only thing removed is attention.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderLayer(nn.Module):
    """Pre-norm transformer block whose attention weights can be returned (nn.TransformerEncoder discards them)."""

    def __init__(self, d: int, n_heads: int, attn_drop: float, ff_drop: float):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.dk = n_heads, d // n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.attn_drop = attn_drop
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(ff_drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(ff_drop)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, m, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, m, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        if return_attn:
            w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dk), dim=-1)   # (B, h, m, m)
            a = w @ v
        else:
            w = None
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, m, d)))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, w


class TabTransformer(nn.Module):
    def __init__(self, vocab_sizes: list[int], n_num: int, d: int = 32, n_layers: int = 4, n_heads: int = 8,
                 attn_drop: float = 0.1, ff_drop: float = 0.1, mlp_hidden: tuple = (512, 256),
                 mlp_drop: float = 0.2, use_transformer: bool = True, emb_dropout: float = 0.1):
        super().__init__()
        self.m, self.d, self.n_num = len(vocab_sizes), d, n_num
        d_col = max(d // 8, 1)                                   # paper's "shared embedding" part
        # One table with per-column offsets == m separate tables, but a single lookup (much faster).
        self.emb = nn.Embedding(max(sum(vocab_sizes), 1), d - d_col)
        self.register_buffer("offsets", torch.tensor([0, *torch.tensor(vocab_sizes).cumsum(0).tolist()[:-1]],
                                                     dtype=torch.long)[: self.m], persistent=False)
        self.col_id = nn.Parameter(torch.randn(self.m, d_col) * 0.02)
        self.use_transformer = use_transformer
        self.layers = nn.ModuleList([EncoderLayer(d, n_heads, attn_drop, ff_drop) for _ in range(n_layers)]) \
            if use_transformer else nn.ModuleList()
        self.final_norm = nn.LayerNorm(d) if use_transformer else nn.Identity()
        self.num_norm = nn.LayerNorm(n_num) if n_num else None
        self.emb_dropout = emb_dropout
        in_dim = self.m * d + n_num
        layers, prev = [], in_dim
        for h in mlp_hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(mlp_drop)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)
        nn.init.normal_(self.emb.weight, std=0.02)

    # ---------------------------------------------------------------- pieces
    def tokens(self, x_cat: torch.Tensor) -> torch.Tensor:
        if self.training and self.emb_dropout > 0:                 # replace tokens by <UNK>=1 (robustness)
            drop = torch.rand_like(x_cat, dtype=torch.float) < self.emb_dropout
            x_cat = torch.where(drop & (x_cat != 0), torch.ones_like(x_cat), x_cat)
        B = x_cat.size(0)
        vals = self.emb(x_cat + self.offsets)
        cols = self.col_id.unsqueeze(0).expand(B, -1, -1)
        return torch.cat([vals, cols], dim=-1)

    def encode(self, x_cat: torch.Tensor, return_attn: bool = False):
        h = self.tokens(x_cat)
        attns = []
        for layer in self.layers:
            h, w = layer(h, return_attn)
            if return_attn:
                attns.append(w)
        return self.final_norm(h), attns

    def forward(self, x_cat, x_num, return_attn: bool = False):
        h, attns = self.encode(x_cat, return_attn)
        parts = [h.flatten(1)]
        if self.n_num:
            parts.append(self.num_norm(x_num))
        logit = self.head(torch.cat(parts, dim=1)).squeeze(-1)
        if return_attn:
            return logit, torch.stack(attns, 1) if attns else None, h   # attn: (B, L, h, m, m)
        return logit


class RTDHead(nn.Module):
    """Replaced-token detection (Stretch A): one binary classifier per column on contextual embeddings."""

    def __init__(self, m: int, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(m, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(m))

    def forward(self, h: torch.Tensor) -> torch.Tensor:   # h (B, m, d) -> (B, m) logits
        return (h * self.w).sum(-1) + self.b


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
