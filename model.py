"""VoxCPM2: a tokenizer-free, diffusion-autoregressive text-to-speech model.

Text and audio share one sequence. Each audio position is one patch of 4 VAE latent frames
(160 ms), so the language models run at 6.25 steps per second of speech.

    text tokens ───embed──────┐
                              ├─> base_lm (28 layers, causal) ─> FSQ ─> lm_hidden ──┬──────────────┐
    audio patches ─LocalEncoder┘                                                    │              ├─> DiT ─> next patch
                  │                                                                 ├─> stop head  │
                  └──────────────────> fusion(lm_hidden, audio embedding) ─> residual_lm (8 layers) ─> res_hidden ┘

- base_lm plans *what* to say next. Its audio-position outputs pass through FSQ (scalar
  quantisation to 19 levels per channel), a bottleneck that keeps it at the semantic level.
- residual_lm sees the FSQ output plus the actual audio embedding and adds the acoustic detail
  (timbre, prosody) that the bottleneck removed.
- The DiT turns both into the next patch by flow matching, conditioned on the previous patch.
- The new patch is encoded and fed back in, and the loop repeats until the stop head fires.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VoxCPM2Config
from .diffusion import FlowMatching, LocalDiT, LocalEncoder
from .transformer import Transformer


class FSQ(nn.Module):
    """Finite scalar quantisation: project down, squash each channel to [-1, 1] with tanh, and
    round it to one of 2*scale + 1 levels. The straight-through trick (x + (round(x) - x).detach())
    lets gradients flow as if no rounding happened."""

    def __init__(self, dim, latent_dim, scale):
        super().__init__()
        self.in_proj = nn.Linear(dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, dim)
        self.scale = scale

    def forward(self, x):
        h = torch.tanh(self.in_proj(x))
        q = torch.round(h * self.scale) / self.scale
        h = h + (q - h).detach() if self.training else q  # same value; only training needs the gradient path
        return self.out_proj(h)


class VoxCPM2(nn.Module):
    def __init__(self, cfg: VoxCPM2Config):
        super().__init__()
        self.cfg = cfg
        lm_dim, dit_dim = cfg.lm.hidden_size, cfg.dit.hidden_size
        self.base_lm = Transformer(cfg.lm)
        self.residual_lm = Transformer(cfg.residual_lm)
        self.feat_encoder = LocalEncoder(cfg.encoder, cfg.feat_dim)
        self.feat_decoder = FlowMatching(LocalDiT(cfg.dit, cfg.feat_dim), cfg.feat_dim, cfg.training_cfg_rate)
        self.fsq_layer = FSQ(lm_dim, cfg.fsq_latent_dim, cfg.fsq_scale)
        self.enc_to_lm_proj = nn.Linear(cfg.encoder.hidden_size, lm_dim)
        self.lm_to_dit_proj = nn.Linear(lm_dim, dit_dim)
        self.res_to_dit_proj = nn.Linear(lm_dim, dit_dim)
        self.fusion_concat_proj = nn.Linear(2 * lm_dim, lm_dim)
        self.stop_proj = nn.Linear(lm_dim, lm_dim)
        self.stop_head = nn.Linear(lm_dim, 2, bias=False)

    def embed_audio(self, patches):
        return self.enc_to_lm_proj(self.feat_encoder(patches))

    def embed_inputs(self, text_tokens, text_mask, audio_feats, audio_mask):
        """Every position is either a text token or an audio patch; the masks pick which embedding it gets."""
        audio_embed = self.embed_audio(audio_feats)
        text_embed = self.base_lm.embed_tokens(text_tokens)
        if self.cfg.lm.use_mup:
            text_embed = text_embed * self.cfg.lm.scale_emb
        combined = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * audio_embed
        return combined, audio_embed

    def stop_logits(self, lm_hidden):
        return self.stop_head(F.silu(self.stop_proj(lm_hidden)))

    def dit_condition(self, lm_hidden, residual_hidden):
        return torch.cat([self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden)], dim=-1)

    # ------------------------------------------------------------------ training
    def forward(self, text_tokens, text_mask, audio_feats, audio_mask, loss_mask, labels):
        """Teacher-forced training on a batch of packed sequences (see pipeline.pack_training_example).

        text_tokens, *_mask, labels: (B, T)   audio_feats: (B, T, 4, 64)
        Returns the flow-matching loss and the stop loss.
        """
        dtype = next(self.parameters()).dtype
        text_mask, audio_mask, loss_mask = (m.to(dtype) for m in (text_mask, audio_mask, loss_mask))
        audio_feats = audio_feats.to(dtype)

        combined, audio_embed = self.embed_inputs(text_tokens, text_mask, audio_feats, audio_mask)
        lm_out = self.base_lm(combined, causal=True)
        lm_out = self.fsq_layer(lm_out) * audio_mask.unsqueeze(-1) + lm_out * text_mask.unsqueeze(-1)
        res_in = self.fusion_concat_proj(torch.cat([lm_out, audio_mask.unsqueeze(-1) * audio_embed], dim=-1))
        res_out = self.residual_lm(res_in, causal=True)

        # Position i must predict patch i from what came *before* it, so shift the LM outputs right by one.
        def shift(x):
            return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)

        lm_hidden, res_hidden = shift(lm_out), shift(res_out)
        prev_patch = shift(audio_feats)

        P = self.cfg.patch_size
        mu = self.dit_condition(lm_hidden, res_hidden).flatten(0, 1)  # (B*T, 2*dit_dim)
        # contiguous() matters only for reproducibility: randn_like fills memory in storage order.
        target = audio_feats.flatten(0, 1).transpose(1, 2).contiguous()  # (B*T, 64, 4)
        cond = prev_patch.flatten(0, 1).transpose(1, 2).contiguous()
        frame_mask = loss_mask.flatten().unsqueeze(-1).expand(-1, P)  # every frame of a target patch counts
        diff_loss = self.feat_decoder.loss(target, mu, cond, frame_mask)

        # Stop loss: 2-way classification at every target patch; label 1 only at the last one.
        stop = F.cross_entropy(self.stop_logits(lm_hidden).transpose(1, 2), labels.long(), reduction="none")
        stop_loss = (stop * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
        return {"loss/diff": diff_loss, "loss/stop": stop_loss}

    # ------------------------------------------------------------------ generation
    @torch.no_grad()
    def generate_patches(self, text_tokens, text_mask, audio_feats, audio_mask, max_len, min_len=2, n_steps=10, cfg_value=2.0):
        """Autoregressively generate audio patches after a prompt sequence.

        Yields one patch (1, 4, 64) at a time, so callers can decode and play while generating.
        """
        dtype = next(self.parameters()).dtype
        text_mask, audio_mask, audio_feats = text_mask.to(dtype), audio_mask.to(dtype), audio_feats.to(dtype)

        # Prefill: run both LMs over the whole prompt once, keeping their keys/values in caches.
        lm_cache, res_cache = self.base_lm.new_cache(), self.residual_lm.new_cache()
        combined, audio_embed = self.embed_inputs(text_tokens, text_mask, audio_feats, audio_mask)
        lm_out = self.base_lm(combined, causal=True, cache=lm_cache)
        lm_out = self.fsq_layer(lm_out) * audio_mask.unsqueeze(-1) + lm_out * text_mask.unsqueeze(-1)
        res_in = self.fusion_concat_proj(torch.cat([lm_out, audio_mask.unsqueeze(-1) * audio_embed], dim=-1))
        res_out = self.residual_lm(res_in, causal=True, cache=res_cache)
        lm_hidden, res_hidden = lm_out[:, -1], res_out[:, -1]
        prev_patch = audio_feats[:, -1]  # zeros unless the prompt ends with audio

        for i in range(max_len):
            mu = self.dit_condition(lm_hidden, res_hidden)
            patch = self.feat_decoder.sample(mu, prev_patch.transpose(1, 2), n_steps, cfg_value, self.cfg.patch_size)
            patch = patch.transpose(1, 2)  # (1, 4, 64)
            yield patch
            prev_patch = patch

            if i > min_len and self.stop_logits(lm_hidden).argmax(-1).item() == 1:
                break

            # Feed the new patch back in: one position for each LM, reusing their caches.
            embed = self.embed_audio(patch.unsqueeze(1))  # (1, 1, hidden)
            lm_hidden = self.fsq_layer(self.base_lm(embed, causal=True, cache=lm_cache))
            res_in = self.fusion_concat_proj(torch.cat([lm_hidden, embed], dim=-1))
            res_hidden = self.residual_lm(res_in, causal=True, cache=res_cache)[:, 0]
            lm_hidden = lm_hidden[:, 0]
