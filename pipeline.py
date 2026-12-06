"""Text in, waveform out: tokenizer + VAE + VoxCPM2, plus the sequence layouts for every mode.

Sequence layouts (one row of tokens and one row of audio patches, aligned position by position):

  zero-shot          [ text..., <audio_start> ]
  reference (clone)  [ <ref_start>, ref audio..., <ref_end>, text..., <audio_start> ]
  continuation       [ prompt text + text..., <audio_start>, prompt audio... ]
  training example   [ text..., <audio_start>, target audio..., <audio_end> ]

At a text position the LM reads the token embedding; at an audio position it reads the patch
embedding. Generation always continues the sequence with new audio patches.
"""

import re

import librosa
import torch

from .config import load_config
from .tokenizer import BPETokenizer
from .weights import load_model, load_vae
from .audio_vae import AudioVAE
from .model import VoxCPM2
from .tokenizer import BPETokenizer


class TTS:
    def __init__(self, model: VoxCPM2, vae: AudioVAE, tokenizer: BPETokenizer, device):
        self.model, self.vae, self.tokenizer, self.device = model, vae, tokenizer, device
        self.patch_size = model.cfg.patch_size
        self.sample_rate = vae.cfg.out_sample_rate

    @classmethod
    def from_pretrained(cls, path, lora=None, device="cuda"):
        cfg = load_config(path)
        model = load_model(path, cfg, device, lora_dir=lora)
        return cls(model, load_vae(path, cfg, device), BPETokenizer(path), device)

    # ------------------------------------------------------------------ audio <-> patches
    def encode_wav(self, path, pad_left=False):
        """Audio file -> (patches, 4, 64) latent patches."""
        audio, _ = librosa.load(path, sr=self.vae.cfg.sample_rate, mono=True)
        audio = torch.from_numpy(audio)
        patch_samples = self.patch_size * self.vae.hop_length
        pad = -audio.numel() % patch_samples
        audio = torch.nn.functional.pad(audio, (pad, 0) if pad_left else (0, pad))
        with torch.no_grad():
            z = self.vae.encode(audio.unsqueeze(0).to(self.device))  # (1, 64, frames)
        return z[0].view(z.size(1), -1, self.patch_size).permute(1, 2, 0).cpu()

    def decode_patches(self, patches):
        """(patches, 4, 64) -> waveform"""
        z = patches.float().reshape(-1, patches.size(-1)).T.unsqueeze(0)  # (1, 64, patches * 4)
        with torch.no_grad():
            return self.vae.decode(z.to(self.device))[0]

    # ------------------------------------------------------------------ prompts
    def build_prompt(self, text, reference=None, prompt_wav=None, prompt_text=None):
        tok, D, P = self.tokenizer, self.vae.cfg.latent_dim, self.patch_size
        tokens, feats, text_mask, audio_mask = [], [], [], []

        def add(tok_ids, patch_feats, is_text):
            n = len(tok_ids)
            tokens.extend(tok_ids)
            feats.append(patch_feats if patch_feats is not None else torch.zeros(n, P, D))
            text_mask.extend([int(is_text)] * n)
            audio_mask.extend([int(not is_text)] * n)

        if reference:
            ref = self.encode_wav(reference)
            add([tok.ref_audio_start], None, True)
            add([0] * len(ref), ref, False)
            add([tok.ref_audio_end], None, True)
        add(tok.encode((prompt_text or "") + text) + [tok.audio_start], None, True)
        if prompt_wav:
            prompt_feat = self.encode_wav(prompt_wav, pad_left=True)  # left pad: the end must be real audio
            add([0] * len(prompt_feat), prompt_feat, False)

        to = lambda x, dt: torch.tensor(x, dtype=dt, device=self.device).unsqueeze(0)
        return (
            to(tokens, torch.long),
            to(text_mask, torch.int32),
            torch.cat(feats).unsqueeze(0).to(self.device),
            to(audio_mask, torch.int32),
        )

    # ------------------------------------------------------------------ generation
    def generate(self, text, reference=None, prompt_wav=None, prompt_text=None, steps=10, cfg_value=2.0, seed=None, max_len=4096, retries=3):
        if (prompt_wav is None) != (prompt_text is None):
            raise ValueError("prompt_wav and prompt_text go together")
        text = re.sub(r"\s+", " ", text.strip())
        tokens, text_mask, feats, audio_mask = self.build_prompt(text, reference, prompt_wav, prompt_text)
        target_len = len(self.tokenizer.encode(text))
        # Speech rarely needs more than ~6 patches per text token; past that, assume it's babbling.
        limit = min(int(target_len * 6 + 10), max_len)

        seed = int(torch.seed() & 0xFFFFFFFF) if seed is None else seed
        for _ in range(retries):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            patches = torch.cat(list(self.model.generate_patches(tokens, text_mask, feats, audio_mask, limit, n_steps=steps, cfg_value=cfg_value)))
            if len(patches) < target_len * 6:
                break
            seed += 1  # ran to the limit without stopping: try another seed, like the reference

        context = 0
        if prompt_wav:
            # The prompt ends with audio: decode its last 3 audio positions first (in the model's
            # dtype, like the reference) so the VAE is warmed up, then cut that audio off again.
            prompt_audio = feats[0, audio_mask[0].bool()].to(patches.dtype)
            context = min(3, len(prompt_audio))
            patches = torch.cat([prompt_audio[-context:], patches])
        audio = self.decode_patches(patches)
        return audio[context * self.patch_size * self.vae.decode_hop :].cpu().numpy()


# ---------------------------------------------------------------------- training data
def pack_training_example(text_ids, latents, patch_size=4, audio_start=101, audio_end=102):
    """One (text, audio) pair -> the training sequence [text, <audio_start>, audio..., <audio_end>].

    latents: (frames, 64). Loss is computed on the audio positions; the stop label is 1 on the
    last audio patch, which teaches the model where speech ends.
    """
    latents = torch.nn.functional.pad(latents, (0, 0, 0, -latents.size(0) % patch_size))
    patches = latents.view(-1, patch_size, latents.size(1))
    L, A = len(text_ids) + 1, len(patches)
    zeros = lambda n: torch.zeros(n, dtype=torch.int32)
    ones = lambda n: torch.ones(n, dtype=torch.int32)
    labels = zeros(L + A + 1)
    labels[-2] = 1
    return {
        "text_tokens": torch.cat([torch.tensor(text_ids + [audio_start], dtype=torch.int32), zeros(A), torch.tensor([audio_end], dtype=torch.int32)]),
        "audio_feats": torch.cat([torch.zeros(L, *patches.shape[1:]), patches, torch.zeros(1, *patches.shape[1:])]),
        "text_mask": torch.cat([ones(L), zeros(A), ones(1)]),
        "audio_mask": torch.cat([zeros(L), ones(A), zeros(1)]),
        "loss_mask": torch.cat([zeros(L), ones(A), zeros(1)]),
        "labels": labels,
    }


def collate(examples):
    """Pad a list of packed examples with zeros to the longest one."""
    T = max(len(e["text_tokens"]) for e in examples)
    batch = {}
    for key in examples[0]:
        rows = [torch.nn.functional.pad(e[key], (0, 0) * (e[key].dim() - 1) + (0, T - len(e[key]))) for e in examples]
        batch[key] = torch.stack(rows)
    return batch
