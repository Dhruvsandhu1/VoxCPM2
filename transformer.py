"""The transformer that VoxCPM2 uses in four places (MiniCPM-4 architecture).

One block:
    x = x + Attention(RMSNorm(x))
    x = x + SwiGLU(RMSNorm(x))
with rotary position embeddings (RoPE) inside attention and grouped-query attention (GQA):
16 query heads share 2 key/value heads, which makes the KV cache 8x smaller.

The same class serves as:
  base_lm      28 layers, causal, reads text tokens + audio embeddings
  residual_lm   8 layers, causal, no RoPE
  feat_encoder 12 layers, bidirectional, over the 5 tokens of one audio patch
  DiT          12 layers, bidirectional, over the 11 tokens of one diffusion step
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * gain. Like LayerNorm but without subtracting the mean or adding a bias."""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        variance = x.float().pow(2).mean(-1, keepdim=True)  # float32 so the squares don't overflow bf16
        return (x * torch.rsqrt(variance + self.eps)).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE: encode position by rotating each (i, i + d/2) pair of query/key channels by angle pos * freq_i.

    The dot product of two rotated vectors then depends only on their distance, so attention
    sees relative positions. LongRoPE divides each frequency by a learned-at-pretraining factor
    to stretch the usable context; for VoxCPM2 the factors are fixed numbers from config.json.
    """

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        d = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2).float() / d))
        stretched = cfg.max_position_embeddings > cfg.rope_original_max_position_embeddings
        factors = cfg.rope_long_factor if stretched else cfg.rope_short_factor
        factors = torch.tensor(factors or [1.0] * (d // 2), dtype=torch.float32)
        ratio = cfg.max_position_embeddings / cfg.rope_original_max_position_embeddings
        scale = math.sqrt(1 + math.log(ratio) / math.log(cfg.rope_original_max_position_embeddings))

        # Precompute cos/sin for every position. Like the reference, the table is converted to the
        # model's dtype together with the weights, so its values are rounded the same way.
        pos = torch.arange(cfg.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(pos, 1.0 / factors) * inv_freq
        angles = torch.cat((freqs, freqs), dim=-1)  # (positions, head_dim)
        self.register_buffer("cos", angles.cos() * scale, persistent=False)
        self.register_buffer("sin", angles.sin() * scale, persistent=False)

    def forward(self, positions):
        return self.cos[positions], self.sin[positions]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, cos, sin):
    """Rotate queries and keys: x*cos + rotate_half(x)*sin, which is a 2-D rotation of each channel pair."""
    q32, k32 = q.float(), k.float()
    q_rot = q32 * cos + rotate_half(q32) * sin
    k_rot = k32 * cos + rotate_half(k32) * sin
    return q_rot.to(q.dtype), k_rot.to(k.dtype)


def scaled_dot_product_attention(q, k, v, causal):
    """softmax(Q K^T / sqrt(d) + mask) V, written out.

    q: (batch, q_heads, q_len, d)   k, v: (batch, kv_heads, k_len, d)
    With a KV cache, k_len > q_len: the queries are the newest positions, the keys cover all positions.
    """
    q_heads, kv_heads = q.size(1), k.size(1)
    # GQA: each group of q_heads // kv_heads query heads reads the same key/value head.
    k = k.repeat_interleave(q_heads // kv_heads, dim=1)
    v = v.repeat_interleave(q_heads // kv_heads, dim=1)

    # Similarity of every query with every key; float32 keeps the softmax accurate.
    scores = q.float() @ k.float().transpose(-2, -1) / math.sqrt(q.size(-1))
    if causal:
        q_len, k_len = q.size(2), k.size(2)
        # Query i is at absolute position i + (k_len - q_len); it may only look at keys at or before it.
        allowed = torch.ones(q_len, k_len, dtype=torch.bool, device=q.device).tril(diagonal=k_len - q_len)
        scores = scores.masked_fill(~allowed, float("-inf"))
    weights = scores.softmax(dim=-1)  # each row sums to 1: how much each position attends to each other
    return weights.to(v.dtype) @ v


class Attention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x, rope, causal, cache=None):
        B, T, _ = x.shape
        # Split the projections into heads: (B, T, heads*d) -> (B, heads, T, d)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = apply_rope(q, k, *rope)
        if cache is not None:
            k, v = cache.append(k, v)  # attend over all earlier positions too
        out = scaled_dot_product_attention(q, k, v, causal)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim))


class SwiGLU(nn.Module):
    """Feed-forward layer: down(silu(gate(x)) * up(x)). The gate decides, per channel, how much of up(x) passes."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)
        # muP shrinks each residual update as depth grows; the released VoxCPM2 has it off (scale 1).
        self.residual_scale = cfg.scale_depth / math.sqrt(cfg.num_hidden_layers) if cfg.use_mup else 1.0

    def forward(self, x, rope, causal, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), rope, causal, cache) * self.residual_scale
        x = x + self.mlp(self.post_attention_layernorm(x)) * self.residual_scale
        return x


class LayerCache:
    """Keys and values of one layer for every position seen so far."""

    def __init__(self):
        self.k = self.v = None

    def append(self, k, v):
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        return self.k, self.v


class KVCache:
    """Lets autoregressive generation process one new position at a time instead of re-reading the whole prefix."""

    def __init__(self, n_layers):
        self.layers = [LayerCache() for _ in range(n_layers)]
        self.length = 0


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.vocab_size > 0:
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rope = RotaryEmbedding(cfg) if cfg.use_rope else None

    def forward(self, x, causal, cache: KVCache = None):
        """x: (B, T, hidden) embeddings. With a cache, x holds only the new positions."""
        start = cache.length if cache is not None else 0
        rope = self.rope(torch.arange(start, start + x.size(1), device=x.device)) if self.rope is not None else None
        for i, layer in enumerate(self.layers):
            x = layer(x, rope, causal, cache.layers[i] if cache is not None else None)
        if cache is not None:
            cache.length += x.size(1)
        return self.norm(x)

    def new_cache(self):
        return KVCache(len(self.layers))
