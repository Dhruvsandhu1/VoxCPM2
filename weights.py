"""Load the released checkpoint (and optionally a LoRA fine-tune) into the from-scratch modules.

Loading uses strict=True: every tensor in the checkpoint must find a parameter of exactly the same
name and shape, and every parameter must be filled. If the architecture differed anywhere, this
would fail.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .audio_vae import AudioVAE
from .config import VoxCPM2Config
from .model import VoxCPM2

PRETRAINED_REPO = "openbmb/VoxCPM2"
PRETRAINED_REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"  # the snapshot verify.py was checked against


def pretrained_path():
    """Folder with the released config.json, model.safetensors, audiovae.pth and tokenizer files.

    Downloads them from Hugging Face on first use (about 5 GB) and reuses the local cache after that.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(PRETRAINED_REPO, revision=PRETRAINED_REVISION)


def build_model(cfg: VoxCPM2Config, device, dtype=torch.bfloat16):
    # Create the parameters directly on the GPU in bf16; building a 2B model in float32 first
    # would need ~9 GB of RAM.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = VoxCPM2(cfg)
    finally:
        torch.set_default_dtype(previous)
    return model.to(dtype)  # also converts the float32 RoPE tables, as the reference does


def load_model(path, cfg: VoxCPM2Config, device, dtype=torch.bfloat16, lora_dir=None):
    model = build_model(cfg, device, dtype)
    model.load_state_dict(load_file(str(Path(path) / "model.safetensors"), device=str(device)), strict=True)
    if lora_dir:
        merge_lora(model, lora_dir)
    return model.eval()


def merge_lora(model, lora_dir):
    """LoRA learns W + (B @ A) * alpha/r with small A, B. Adding that product into W once gives the
    fine-tuned model with no extra cost per step."""
    lora_dir = Path(lora_dir)
    info = json.loads((lora_dir / "lora_config.json").read_text(encoding="utf-8"))["lora_config"]
    scaling = info["alpha"] / info["r"]
    lora = load_file(str(lora_dir / "lora_weights.safetensors"))
    params = dict(model.named_parameters())
    with torch.no_grad():
        for key in lora:
            if not key.endswith(".lora_A"):
                continue
            prefix = key[: -len(".lora_A")]
            weight = params[prefix + ".weight"]
            delta = lora[prefix + ".lora_B"].float() @ lora[key].float()
            weight.copy_((weight.float() + delta.to(weight.device) * scaling).to(weight.dtype))


def load_vae(path, cfg: VoxCPM2Config, device):
    vae = AudioVAE(cfg.audio_vae)
    state = torch.load(Path(path) / "audiovae.pth", map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    # Weight normalisation stores each conv weight as a direction v and a per-channel length g:
    # weight = v * (g / |v|). Fold them into the plain weight our convolutions use.
    folded = {}
    for key, value in state.items():
        if key.endswith(".weight_v"):
            prefix = key[: -len(".weight_v")]
            g = state[prefix + ".weight_g"]
            norm = value.norm(dim=tuple(range(1, value.dim())), keepdim=True)
            folded[prefix + ".weight"] = value * (g / norm)
        elif not key.endswith(".weight_g"):
            folded[key] = value
    vae.load_state_dict(folded, strict=True)
    return vae.to(device).float().eval()
