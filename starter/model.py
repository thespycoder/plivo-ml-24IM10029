"""Small GPT in plain PyTorch. Config-driven so one file supports every
experiment: each run's behaviour is fully determined by the fields saved in
its checkpoint, and evaluate.py rebuilds the exact same model.

All new knobs default to the ORIGINAL baseline behaviour, so turning one on
isolates a single change.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 256
    block_size = 128
    n_layer = 4
    n_head = 4
    n_embd = 160
    dropout = 0.0
    tie_weights = False
    # --- new, all default to baseline behaviour ---
    pos_type = "learned"     # "learned" | "rope"
    norm_type = "layernorm"  # "layernorm" | "rmsnorm"
    mlp = "gelu"             # "gelu" (4x) | "swiglu"
    mlp_ratio = 4.0          # hidden multiplier for the gelu MLP
    init_std = 0.05          # baseline init std
    scale_residual = False   # scale residual-projection init by 1/sqrt(2*L)
    rope_base = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        n = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return n * self.weight


def make_norm(cfg):
    return RMSNorm(cfg.n_embd) if cfg.norm_type == "rmsnorm" \
        else nn.LayerNorm(cfg.n_embd)


def build_rope_cache(T, hd, base, device, dtype):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(T, device=device).float()
    freqs = torch.outer(t, inv)              # (T, hd/2)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x, cos, sin):
    # x: (B, nh, T, hd)
    T = x.shape[-2]
    cos = cos[:T][None, None]
    sin = sin[:T][None, None]
    x1, x2 = x[..., ::2], x[..., 1::2]
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos
    out = torch.empty_like(x)
    out[..., ::2] = rx1
    out[..., 1::2] = rx2
    return out


class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.pos_type = cfg.pos_type
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.dropout = cfg.dropout

    def forward(self, x, rope=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.kind = cfg.mlp
        if cfg.mlp == "swiglu":
            hidden = int(cfg.mlp_ratio * cfg.n_embd)
            self.w1 = nn.Linear(cfg.n_embd, hidden)   # gate
            self.w3 = nn.Linear(cfg.n_embd, hidden)   # value
            self.w2 = nn.Linear(hidden, cfg.n_embd)   # out
        else:
            hidden = int(cfg.mlp_ratio * cfg.n_embd)
            self.fc = nn.Linear(cfg.n_embd, hidden)
            self.proj = nn.Linear(hidden, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        if self.kind == "swiglu":
            return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = SelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, rope=None):
        x = x + self.attn(self.ln1(x), rope)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.use_rope = (cfg.pos_type == "rope")
        if not self.use_rope:
            self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = make_norm(cfg)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        if getattr(cfg, "scale_residual", False):
            scale = 1.0 / math.sqrt(2 * cfg.n_layer)
            for name, p in self.named_parameters():
                if name.endswith("proj.weight") or name.endswith("w2.weight"):
                    with torch.no_grad():
                        p.mul_(scale)
        self._rope_cache = None

    def _init(self, m):
        std = getattr(self.cfg, "init_std", 0.05)
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)

    def _rope(self, T, device, dtype):
        if self._rope_cache is None or self._rope_cache[0].shape[0] < T:
            hd = self.cfg.n_embd // self.cfg.n_head
            self._rope_cache = build_rope_cache(
                max(T, self.cfg.block_size), hd, self.cfg.rope_base,
                device, dtype)
        return self._rope_cache

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        rope = None
        if self.use_rope:
            rope = self._rope(T, idx.device, x.dtype)
        else:
            pos = torch.arange(T, device=idx.device)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x, rope)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss

    def n_params(self):
        # count tied weights once (matches checkpoint storage)
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total
