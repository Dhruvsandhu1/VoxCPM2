"""The "local" modules that work on one audio patch (4 latent frames = 160 ms) at a time.

LocalEncoder  patch -> one embedding the LMs can read (a [CLS]-style transformer)
LocalDiT      predicts the flow-matching velocity for one noisy patch
FlowMatching  the sampler (noise -> patch, with classifier-free guidance) and the training loss

Flow matching in one paragraph: pick a time t in (0, 1) and blend the real patch x1 with Gaussian
noise z: x_t = (1 - t) * x1 + t * z. The straight line from data to noise has constant velocity
v = z - x1. The DiT is trained to predict v from x_t (plus t and the conditioning). To generate,
start from pure noise at t = 1 and step towards t = 0: x <- x - dt * v_predicted.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import Transformer


class LocalEncoder(nn.Module):
    """Summarise a patch of 4 latent frames as one vector, via a learned [CLS] token."""

    def __init__(self, cfg, feat_dim):
        super().__init__()
        self.in_proj = nn.Linear(feat_dim, cfg.hidden_size)
        self.special_token = nn.Parameter(torch.randn(1, 1, 1, cfg.hidden_size))
        self.encoder = Transformer(cfg)

    def forward(self, patches):
        """patches: (B, T, 4, 64) -> (B, T, hidden)"""
        B, T, P, _ = patches.shape
        x = self.in_proj(patches)
        x = torch.cat([self.special_token.expand(B, T, 1, -1), x], dim=2)  # (B, T, 1 + 4, hidden)
        out = self.encoder(x.reshape(B * T, P + 1, -1), causal=False)
        return out[:, 0].reshape(B, T, -1)  # the [CLS] position has attended to all 4 frames


def timestep_embedding(t, dim, scale=1000):
    """Sinusoidal embedding of the diffusion time (like Transformer position encodings).
    Computed in t's dtype, as the reference does, so values round identically."""
    half = dim // 2
    freqs = torch.exp(torch.arange(half, dtype=t.dtype, device=t.device) * -(math.log(10000) / (half - 1)))
    angles = scale * t.unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class TimestepMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class LocalDiT(nn.Module):
    """Diffusion transformer over one patch. Input sequence (11 tokens for VoxCPM2):
        [mu tokens (2)] [time (1)] [previous patch (4)] [noisy patch (4)]
    mu carries what the two LMs want said next; the previous patch keeps the audio continuous.
    Attention is bidirectional, and only the last 4 positions are read out as the velocity.
    """

    def __init__(self, cfg, feat_dim):
        super().__init__()
        h = cfg.hidden_size
        self.in_proj = nn.Linear(feat_dim, h)
        self.cond_proj = nn.Linear(feat_dim, h)
        self.out_proj = nn.Linear(h, feat_dim)
        self.time_mlp = TimestepMLP(h)
        # Reserved for "mean flow" training (predicting average velocity over a step of size dt).
        # VoxCPM2 doesn't use it: dt is always 0, so this adds the same learned vector every time.
        self.delta_time_mlp = TimestepMLP(h)
        self.decoder = Transformer(cfg)

    def forward(self, x, mu, t, cond, dt):
        """x: (N, 64, 4) noisy patch, mu: (N, 2*hidden), t, dt: (N,), cond: (N, 64, 4) previous patch"""
        h = self.in_proj.out_features
        x = self.in_proj(x.transpose(1, 2))
        cond = self.cond_proj(cond.transpose(1, 2))
        time = self.time_mlp(timestep_embedding(t, h).to(x.dtype)) + self.delta_time_mlp(timestep_embedding(dt, h).to(x.dtype))
        mu = mu.view(x.size(0), -1, h)
        seq = torch.cat([mu, time.unsqueeze(1), cond, x], dim=1)
        out = self.decoder(seq, causal=False)
        out = out[:, mu.size(1) + 1 + cond.size(1) :]  # the noisy-patch positions
        return self.out_proj(out).transpose(1, 2)


class FlowMatching(nn.Module):
    def __init__(self, estimator: LocalDiT, feat_dim, training_cfg_rate=0.1):
        super().__init__()
        self.estimator = estimator
        self.feat_dim = feat_dim
        self.training_cfg_rate = training_cfg_rate

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, mu, cond, n_steps=10, cfg_value=2.0, patch_size=4, sway=1.0):
        """Generate one patch (N, 64, patch_size) by integrating from noise (t=1) to data (t=0)."""
        x = torch.randn(mu.size(0), self.feat_dim, patch_size, device=mu.device, dtype=mu.dtype)
        # Time grid 1 -> 0. "Sway sampling" bends it so more steps land near t=1, where the
        # coarse structure is decided.
        t_grid = torch.linspace(1, 0, n_steps + 1, device=mu.device, dtype=mu.dtype)
        t_grid = t_grid + sway * (torch.cos(torch.pi / 2 * t_grid) - 1 + t_grid)

        # CFG-Zero*: at the very first step the velocity estimate is poor, so take a zero step.
        zero_steps = max(1, int(len(t_grid) * 0.04))
        t, dt = t_grid[0], t_grid[0] - t_grid[1]
        for step in range(1, len(t_grid)):
            if step <= zero_steps:
                v = torch.zeros_like(x)
            else:
                v = self.guided_velocity(x, mu, t, cond, cfg_value)
            x = x - dt * v  # Euler step towards t = 0
            t = t - dt
            if step < len(t_grid) - 1:
                dt = t - t_grid[step + 1]
        return x

    def guided_velocity(self, x, mu, t, cond, cfg_value):
        """Classifier-free guidance: run the DiT with and without mu in one batch and push the
        prediction further in the direction the condition adds."""
        b = x.size(0)
        v_both = self.estimator(
            torch.cat([x, x]),
            torch.cat([mu, torch.zeros_like(mu)]),  # second half: unconditional
            t.expand(2 * b),
            torch.cat([cond, cond]),
            torch.zeros(2 * b, device=x.device, dtype=x.dtype),
        )
        v_cond, v_uncond = v_both[:b], v_both[b:]
        # CFG-Zero*: rescale the unconditional prediction by its projection onto the conditional one.
        dot = (v_cond.reshape(b, -1) * v_uncond.reshape(b, -1)).sum(1, keepdim=True)
        st = (dot / (v_uncond.reshape(b, -1).pow(2).sum(1, keepdim=True) + 1e-8)).view(b, 1, 1)
        return v_uncond * st + cfg_value * (v_cond - v_uncond * st)

    # ------------------------------------------------------------------ training
    def loss(self, x1, mu, cond, mask):
        """Flow-matching loss for a batch of real patches.

        x1: (N, 64, 4) target patches   mu: (N, 2*hidden) LM conditioning
        cond: (N, 64, 4) previous patches   mask: (N, 4) which frames count towards the loss

        The random draws below follow the reference's order exactly (including four whose
        results are unused with VoxCPM2's settings), so verify.py can compare losses at the same seed.
        """
        N = x1.size(0)
        # Drop the condition for ~10% of samples: the DiT also learns the unconditional velocity that CFG needs.
        keep = torch.rand(N, device=x1.device) > self.training_cfg_rate
        mu = mu * keep.view(-1, 1)
        torch.rand(N, device=x1.device)  # reference: noisy-condition augmentation (probability 0)
        torch.randn_like(cond)  #          and its noise (scale 0)

        # t ~ logit-normal(-0.4, 1): sigmoid of a Gaussian concentrates t in the middle of (0, 1).
        torch.randn(N, device=x1.device, dtype=x1.dtype)  # reference: second time "r", only used by mean flow
        t = torch.sigmoid(torch.randn(N, device=x1.device, dtype=x1.dtype) - 0.4)
        torch.rand(N, device=x1.device, dtype=x1.dtype)  # reference: mean-flow mixing mask (probability 0)

        z = torch.randn_like(x1)
        x_t = (1 - t.view(-1, 1, 1)) * x1 + t.view(-1, 1, 1) * z
        target_velocity = z - x1
        pred = self.estimator(x_t, mu, t, cond, torch.zeros_like(t))

        per_frame = F.mse_loss(pred, target_velocity, reduction="none").mean(dim=1)  # (N, 4)
        return (per_frame * mask).sum() / mask.sum().clamp(min=1.0)
