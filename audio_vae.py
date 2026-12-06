"""AudioVAE V2: waveform <-> 64-channel latent frames at 25 per second.

Encoder: 16 kHz audio, downsampled 2*5*8*8 = 640x  -> 25 frames/s of 64-dim latents
Decoder: 25 frames/s, upsampled 8*6*5*2*2*2 = 1920x -> 48 kHz audio
Asking the decoder for 3x the input rate makes it a built-in super-resolution model; a
learned per-channel scale and bias tell each decoder stage which output rate is wanted.

Every convolution is causal (pads only on the left), so output sample t never depends on
input after t. That is what lets the decoder stream audio as latents arrive.

The released weights were trained with weight normalisation (weight = g * v / |v|). Inference
only needs the resulting weight, so these are plain convolutions and weights.py folds g and v
together when loading. Training the VAE itself (GAN discriminators + mel loss) isn't part of
the released code, so it isn't reproduced here.

Module names and nn.Sequential indices mirror the checkpoint's parameter names.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import AudioVAEConfig


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1, groups=1, bias=True, left_pad=None):
        super().__init__(in_ch, out_ch, kernel_size, stride=stride, dilation=dilation, groups=groups, bias=bias)
        self.left_pad = (kernel_size - 1) * dilation if left_pad is None else left_pad

    def forward(self, x):
        return super().forward(F.pad(x, (self.left_pad, 0)))


class CausalConvTranspose1d(nn.ConvTranspose1d):
    """Upsample by `stride`. A transposed conv with kernel 2*stride produces `stride` extra samples
    at the end that depend on future input; dropping them keeps it causal."""

    def __init__(self, in_ch, out_ch, stride):
        super().__init__(in_ch, out_ch, kernel_size=2 * stride, stride=stride)
        self.trim = stride

    def forward(self, x):
        return super().forward(x)[..., : -self.trim]


class Snake(nn.Module):
    """x + sin^2(alpha*x) / alpha. A periodic activation that suits audio's oscillating signals."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class ResidualUnit(nn.Module):
    """Dilated depthwise conv (kernel 7) + 1x1 conv, added back to the input."""

    def __init__(self, dim, dilation):
        super().__init__()
        self.block = nn.Sequential(
            Snake(dim),
            CausalConv1d(dim, dim, 7, dilation=dilation, groups=dim),
            Snake(dim),
            CausalConv1d(dim, dim, 1),
        )

    def forward(self, x):
        return x + self.block(x)


class EncoderBlock(nn.Module):
    """Three residual units (dilations 1, 3, 9 see ever wider context), then a strided conv that
    downsamples time by `stride` and doubles the channels."""

    def __init__(self, out_dim, stride):
        super().__init__()
        in_dim = out_dim // 2
        self.block = nn.Sequential(
            ResidualUnit(in_dim, 1),
            ResidualUnit(in_dim, 3),
            ResidualUnit(in_dim, 9),
            Snake(in_dim),
            CausalConv1d(in_dim, out_dim, 2 * stride, stride=stride, left_pad=stride),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, cfg: AudioVAEConfig):
        super().__init__()
        dim = cfg.encoder_dim
        blocks = [CausalConv1d(1, dim, 7)]
        for stride in cfg.encoder_rates:
            dim *= 2
            blocks.append(EncoderBlock(dim, stride))
        self.block = nn.Sequential(*blocks)
        self.fc_mu = CausalConv1d(dim, cfg.latent_dim, 3)
        self.fc_logvar = CausalConv1d(dim, cfg.latent_dim, 3)  # only used when training the VAE (KL term)

    def forward(self, x):
        return self.fc_mu(self.block(x))


class DecoderBlock(nn.Module):
    def __init__(self, in_dim, out_dim, stride):
        super().__init__()
        self.input_channels = in_dim
        self.block = nn.Sequential(
            Snake(in_dim),
            CausalConvTranspose1d(in_dim, out_dim, stride),
            ResidualUnit(out_dim, 1),
            ResidualUnit(out_dim, 3),
            ResidualUnit(out_dim, 9),
        )

    def forward(self, x):
        return self.block(x)


class SampleRateCondition(nn.Module):
    """x * scale[bucket] + bias[bucket]: steers a decoder stage towards the requested output rate."""

    def __init__(self, dim, n_buckets):
        super().__init__()
        self.scale_embed = nn.Embedding(n_buckets, dim)
        self.bias_embed = nn.Embedding(n_buckets, dim)

    def forward(self, x, bucket):
        return x * self.scale_embed(bucket).unsqueeze(-1) + self.bias_embed(bucket).unsqueeze(-1)


class Decoder(nn.Module):
    def __init__(self, cfg: AudioVAEConfig):
        super().__init__()
        ch = cfg.decoder_dim
        layers = [
            CausalConv1d(cfg.latent_dim, cfg.latent_dim, 7, groups=cfg.latent_dim),  # depthwise
            CausalConv1d(cfg.latent_dim, ch, 1),
        ]
        for i, stride in enumerate(cfg.decoder_rates):
            layers.append(DecoderBlock(ch // 2**i, ch // 2 ** (i + 1), stride))
        out_dim = ch // 2 ** len(cfg.decoder_rates)
        layers += [Snake(out_dim), CausalConv1d(out_dim, 1, 7), nn.Tanh()]  # tanh keeps samples in [-1, 1]
        self.model = nn.ModuleList(layers)

        self.register_buffer("sr_bin_boundaries", torch.tensor(cfg.sr_bin_boundaries, dtype=torch.int32))
        n_buckets = len(cfg.sr_bin_boundaries) + 1
        self.sr_cond_model = nn.ModuleDict(
            {str(i): SampleRateCondition(layer.input_channels, n_buckets) for i, layer in enumerate(layers) if isinstance(layer, DecoderBlock)}
        )

    def forward(self, z, sample_rate):
        bucket = torch.bucketize(sample_rate, self.sr_bin_boundaries)
        x = z
        for i, layer in enumerate(self.model):
            if str(i) in self.sr_cond_model:
                x = self.sr_cond_model[str(i)](x, bucket)
            x = layer(x)
        return x


class AudioVAE(nn.Module):
    def __init__(self, cfg: AudioVAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.hop_length = math.prod(cfg.encoder_rates)  # input samples per latent frame (640)
        self.decode_hop = math.prod(cfg.decoder_rates)  # output samples per latent frame (1920)

    def encode(self, audio):
        """audio: (B, samples) at cfg.sample_rate -> latents (B, 64, frames)"""
        x = audio.unsqueeze(1)
        x = F.pad(x, (0, -x.size(-1) % self.hop_length))  # whole frames only
        return self.encoder(x)

    def decode(self, z):
        """latents (B, 64, frames) -> audio (B, frames * 1920) at cfg.out_sample_rate"""
        sr = torch.tensor([self.cfg.out_sample_rate], device=z.device, dtype=torch.int32)
        return self.decoder(z, sr).squeeze(1)
