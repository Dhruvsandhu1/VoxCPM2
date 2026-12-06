"""Model hyperparameters, read from the same config.json the released checkpoint ships with."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass
class TransformerConfig:
    hidden_size: int
    intermediate_size: int  # width of the SwiGLU feed-forward layer
    num_attention_heads: int
    num_key_value_heads: int  # fewer K/V heads than Q heads = grouped-query attention
    num_hidden_layers: int
    head_dim: int
    vocab_size: int = 0  # 0 = this transformer takes embeddings, not token ids
    rms_norm_eps: float = 1e-5
    use_rope: bool = True
    rope_theta: float = 10000.0
    max_position_embeddings: int = 32768
    rope_original_max_position_embeddings: int = 32768
    rope_short_factor: list = field(default_factory=list)  # LongRoPE per-frequency stretch factors
    rope_long_factor: list = field(default_factory=list)
    use_mup: bool = False  # muP residual scaling; off in the released VoxCPM2
    scale_depth: float = 1.0
    scale_emb: float = 1.0


@dataclass
class AudioVAEConfig:
    encoder_dim: int = 128
    encoder_rates: list = field(default_factory=lambda: [2, 5, 8, 8])
    latent_dim: int = 64
    decoder_dim: int = 2048
    decoder_rates: list = field(default_factory=lambda: [8, 6, 5, 2, 2, 2])
    sample_rate: int = 16000  # encoder input rate
    out_sample_rate: int = 48000  # decoder output rate
    sr_bin_boundaries: list = field(default_factory=lambda: [20000, 30000, 40000])


@dataclass
class VoxCPM2Config:
    lm: TransformerConfig  # text-semantic LM ("base_lm")
    residual_lm: TransformerConfig  # residual acoustic LM
    encoder: TransformerConfig  # local encoder: one audio patch -> one embedding
    dit: TransformerConfig  # local diffusion transformer: embedding -> one audio patch
    audio_vae: AudioVAEConfig
    patch_size: int = 4  # VAE frames per LM step
    feat_dim: int = 64  # VAE latent channels
    fsq_latent_dim: int = 512
    fsq_scale: int = 9
    # flow matching
    training_cfg_rate: float = 0.1  # how often the condition is dropped during training (enables CFG)


def check_supported(raw):
    """Fail loudly on reference-code options this implementation leaves out (all off in VoxCPM2)."""
    cfm = raw["dit_config"].get("cfm_config", {})
    vae = raw.get("audio_vae_config") or {}
    unsupported = {
        "dit_config.dit_mean_mode": raw["dit_config"].get("dit_mean_mode", False),
        "cfm_config.solver != euler": cfm.get("solver", "euler") != "euler",
        "cfm_config.t_scheduler != log-norm": cfm.get("t_scheduler", "log-norm") != "log-norm",
        "cfm_config.noise_cond_prob_range": any(cfm.get("noise_cond_prob_range", [0.0, 0.0])),
        "audio_vae_config.depthwise = false": not vae.get("depthwise", True),
        "audio_vae_config.use_noise_block": vae.get("use_noise_block", False),
        "audio_vae_config.cond_type != scale_bias": vae.get("cond_type", "scale_bias") != "scale_bias",
        "audio_vae_config.cond_out_layer": vae.get("cond_out_layer", False),
    }
    used = [name for name, on in unsupported.items() if on]
    if used:
        raise NotImplementedError(f"config.json uses options this implementation doesn't support: {used}")


def load_config(path) -> VoxCPM2Config:
    """Build the config from a checkpoint folder's config.json."""
    raw = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    check_supported(raw)
    lm = raw["lm_config"]
    rope = lm["rope_scaling"]
    base = TransformerConfig(
        hidden_size=lm["hidden_size"],
        intermediate_size=lm["intermediate_size"],
        num_attention_heads=lm["num_attention_heads"],
        num_key_value_heads=lm["num_key_value_heads"],
        num_hidden_layers=lm["num_hidden_layers"],
        head_dim=lm.get("kv_channels") or lm["hidden_size"] // lm["num_attention_heads"],
        vocab_size=lm["vocab_size"],
        rms_norm_eps=lm["rms_norm_eps"],
        rope_theta=lm["rope_theta"],
        max_position_embeddings=lm["max_position_embeddings"],
        rope_original_max_position_embeddings=rope["original_max_position_embeddings"],
        rope_short_factor=rope["short_factor"],
        rope_long_factor=rope["long_factor"],
        use_mup=lm.get("use_mup", True),
        scale_depth=lm["scale_depth"],
        scale_emb=lm["scale_emb"],
    )

    # The other three transformers reuse the LM's settings with their own sizes, like the reference code.
    def local(c):
        return replace(
            base,
            hidden_size=c["hidden_dim"],
            intermediate_size=c["ffn_dim"],
            num_attention_heads=c["num_heads"],
            num_hidden_layers=c["num_layers"],
            head_dim=c.get("kv_channels") or c["hidden_dim"] // c["num_heads"],
            vocab_size=0,
        )

    residual = replace(
        base,
        num_hidden_layers=raw.get("residual_lm_num_layers", 8),
        vocab_size=0,
        use_rope=not raw.get("residual_lm_no_rope", False),
    )
    vae = raw.get("audio_vae_config") or {}
    return VoxCPM2Config(
        lm=base,
        residual_lm=residual,
        encoder=local(raw["encoder_config"]),
        dit=local(raw["dit_config"]),
        audio_vae=AudioVAEConfig(**{k: v for k, v in vae.items() if k in AudioVAEConfig.__dataclass_fields__}),
        patch_size=raw.get("patch_size", 4),
        feat_dim=raw.get("feat_dim", 64),
        fsq_latent_dim=raw.get("scalar_quantization_latent_dim", 512),
        fsq_scale=raw.get("scalar_quantization_scale", 9),
        training_cfg_rate=raw["dit_config"]["cfm_config"].get("training_cfg_rate", 0.1),
    )
