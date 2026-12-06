"""Check the from-scratch implementation against the original VoxCPM2 code (src/voxcpm).

Both models get identical inputs and weights, piece by piece:
tokenizer, VAE encode/decode, local encoder, both LMs (incl. the KV-cache step), DiT,
the training losses at a fixed seed, and full generation at a fixed seed.

The two models don't fit on an 8 GB GPU together, so the reference runs first and its outputs
are kept on the CPU.

    python -m from_scratch.verify
    python -m from_scratch.verify --data data/trump   # any folder with val.jsonl + clips

Run it from the root of the original VoxCPM repository, so that src/voxcpm is importable.
"""

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path

import librosa
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TEXT = "We are going to build something tremendous, believe me."


def generation_modes(clip, clip_text):
    """(name, reference-code arguments, from-scratch arguments, seed) for each prompt layout."""
    return [
        ("zero-shot", {}, {}, 42),
        ("voice clone", {"reference_wav_path": clip}, {"reference": clip}, 7),
        ("continuation", {"prompt_wav_path": clip, "prompt_text": clip_text}, {"prompt_wav": clip, "prompt_text": clip_text}, 11),
    ]


def make_inputs(clip, text_ids):
    g = torch.Generator().manual_seed(0)
    return {
        "wav": torch.from_numpy(librosa.load(clip, sr=16000, mono=True)[0]),
        "lm_x": torch.randn(1, 40, 2048, generator=g) * 0.5,
        "dit_x": torch.randn(2, 64, 4, generator=g),
        "dit_mu": torch.randn(2, 2048, generator=g),
        "dit_t": torch.rand(2, generator=g),
        "dit_cond": torch.randn(2, 64, 4, generator=g),
        "text_ids": text_ids,
    }


def run_reference(path, inp, clip):
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    from voxcpm.training.packers import AudioFeatureProcessingPacker

    m = VoxCPM2Model.from_local(path, optimize=False)
    dev, bf = m.device, torch.bfloat16
    out = {}
    with torch.inference_mode():
        z = m.audio_vae.encode(inp["wav"].view(1, 1, -1).to(dev), 16000)
        out["vae_encode"] = z.cpu()
        out["vae_decode"] = m.audio_vae.decode(z)[:, 0].cpu()
        patches = z[0].view(64, -1, 4).permute(1, 2, 0).unsqueeze(0).to(bf)
        out["local_encoder"] = m.feat_encoder(patches).cpu()

        x = inp["lm_x"].to(dev, bf)
        out["base_lm"] = m.base_lm(inputs_embeds=x, is_causal=True)[0].cpu()
        _, kv = m.base_lm(inputs_embeds=x[:, :-1], is_causal=True)
        m.base_lm.kv_cache.fill_caches(kv)
        out["base_lm_step"] = m.base_lm.forward_step(x[:, -1], torch.tensor([x.size(1) - 1], device=dev)).cpu()
        out["residual_lm"] = m.residual_lm(inputs_embeds=x, is_causal=True)[0].cpu()

        d = {k: inp[k].to(dev, bf) for k in ("dit_x", "dit_mu", "dit_t", "dit_cond")}
        out["dit"] = m.feat_decoder.estimator(d["dit_x"], d["dit_mu"], d["dit_t"], d["dit_cond"], torch.zeros_like(d["dit_t"])).cpu()

        # Training batch, built by the reference's own packer from the waveform.
        packer = AudioFeatureProcessingPacker(1, 8192, 4, 64, m.audio_vae)
        packed = packer.process_tts_data(inp["wav"].to(dev), torch.tensor(inp["text_ids"], dtype=torch.int32, device=dev))
        names = ["text_tokens", "audio_feats", "text_mask", "audio_mask", "loss_mask", "labels"]
        out["packed"] = {k: v.cpu() for k, v in zip(names, packed)}
        batch = {k: v.unsqueeze(0).to(dev) for k, v in zip(names, packed)}
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        losses = m(**batch, position_ids=None)
        out["loss/diff"], out["loss/stop"] = losses["loss/diff"].float().cpu(), losses["loss/stop"].float().cpu()

        for name, ref_args, _, seed in generation_modes(clip, inp["clip_text"]):
            out["gen/" + name] = m.generate(target_text=TEXT, inference_timesteps=10, cfg_value=2.0, seed=seed, **ref_args)[0].float().cpu()
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_ours(path, inp, clip):
    from from_scratch.pipeline import TTS, pack_training_example

    tts = TTS.from_pretrained(path)
    m, dev, bf = tts.model, tts.device, torch.bfloat16
    out = {}
    with torch.inference_mode():
        z = tts.vae.encode(inp["wav"].unsqueeze(0).to(dev))
        out["vae_encode"] = z.cpu()
        out["vae_decode"] = tts.vae.decode(z).cpu()
        patches = z[0].view(64, -1, 4).permute(1, 2, 0).unsqueeze(0).to(bf)
        out["local_encoder"] = m.feat_encoder(patches).cpu()

        x = inp["lm_x"].to(dev, bf)
        out["base_lm"] = m.base_lm(x, causal=True).cpu()
        cache = m.base_lm.new_cache()
        m.base_lm(x[:, :-1], causal=True, cache=cache)
        out["base_lm_step"] = m.base_lm(x[:, -1:], causal=True, cache=cache)[:, 0].cpu()
        out["residual_lm"] = m.residual_lm(x, causal=True).cpu()

        d = {k: inp[k].to(dev, bf) for k in ("dit_x", "dit_mu", "dit_t", "dit_cond")}
        out["dit"] = m.feat_decoder.estimator(d["dit_x"], d["dit_mu"], d["dit_t"], d["dit_cond"], torch.zeros_like(d["dit_t"])).cpu()

        wav = inp["wav"]
        wav = torch.nn.functional.pad(wav, (0, -wav.numel() % (4 * tts.vae.hop_length)))
        latents = tts.vae.encode(wav.unsqueeze(0).to(dev))[0].T.cpu()
        out["packed"] = pack_training_example(inp["text_ids"], latents)
        batch = {k: v.unsqueeze(0).to(dev) for k, v in out["packed"].items()}
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        losses = m(**batch)
        out["loss/diff"], out["loss/stop"] = losses["loss/diff"].float().cpu(), losses["loss/stop"].float().cpu()

        for name, _, our_args, seed in generation_modes(clip, inp["clip_text"]):
            out["gen/" + name] = torch.from_numpy(tts.generate(TEXT, steps=10, cfg_value=2.0, seed=seed, retries=1, **our_args)).float()
    return out


def compare_generation(name, ours, ref, indent=""):
    patch_samples = 4 * 1920
    line = f"{indent}{'generation ' + name:28s} {len(ours) // patch_samples} vs {len(ref) // patch_samples} patches"
    if len(ours) == len(ref):
        line += f", audio rel. error {rel_err(ours, ref):.2e}"
    print(line)


def check_exact(path, clip, clip_text):
    """bf16 rounding hides small mistakes, so also compare a tiny random-weight VoxCPM2 in float32.

    Same weights in both implementations, TF32 off: if the maths is the same, every output,
    the losses and the generated patches should agree to ~1e-6.
    """
    from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig
    from voxcpm.modules.audiovae import AudioVAEV2
    from transformers import LlamaTokenizerFast

    from from_scratch.config import load_config
    from from_scratch.pipeline import TTS, pack_training_example
    from from_scratch.tokenizer import BPETokenizer
    from from_scratch.weights import build_model, load_vae

    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    raw = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    raw["lm_config"].update(hidden_size=256, intermediate_size=512, num_attention_heads=2, num_hidden_layers=2)
    raw["residual_lm_num_layers"] = 2
    for key in ("encoder_config", "dit_config"):
        raw[key].update(hidden_dim=128, ffn_dim=256, num_heads=2, num_layers=2)
    raw.update(scalar_quantization_latent_dim=64, dtype="float32")
    tiny_dir = Path(tempfile.mkdtemp())
    (tiny_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    torch.manual_seed(0)
    vae = AudioVAEV2()
    vae_state = torch.load(Path(path) / "audiovae.pth", map_location="cpu", weights_only=True)
    vae.load_state_dict(vae_state.get("state_dict", vae_state))  # the real VAE, so decoded audio is comparable
    ref = VoxCPM2Model(VoxCPMConfig.model_validate(raw), LlamaTokenizerFast.from_pretrained(path), vae, device="cuda")
    ref = ref.to("cuda").float().eval()
    ours = build_model(load_config(tiny_dir), "cuda", torch.float32).eval()
    ours.load_state_dict({k: v for k, v in ref.state_dict().items() if not k.startswith("audio_vae.")}, strict=True)
    cfg = load_config(tiny_dir)
    tts = TTS(ours, load_vae(path, cfg, "cuda"), BPETokenizer(path), "cuda")

    results = {}
    with torch.inference_mode():
        g = torch.Generator().manual_seed(1)
        latents = torch.randn(48, 64, generator=g)
        batch = {k: v.unsqueeze(0).cuda() for k, v in pack_training_example(tts.tokenizer.encode(TEXT), latents).items()}
        for name, fn in [("ref", lambda: ref(**batch, position_ids=None)), ("ours", lambda: ours(**batch))]:
            torch.manual_seed(5)
            torch.cuda.manual_seed_all(5)
            results[name] = fn()
        for k in ("loss/diff", "loss/stop"):
            print(f"  {k:26s} ours {results['ours'][k].item():.7f}  original {results['ref'][k].item():.7f}")

        for name, ref_args, our_args, seed in generation_modes(clip, clip_text):
            a = ref.generate(target_text=TEXT, inference_timesteps=10, cfg_value=2.0, seed=seed, **ref_args)[0].float().cpu()
            b = torch.from_numpy(tts.generate(TEXT, steps=10, cfg_value=2.0, seed=seed, retries=1, **our_args)).float()
            compare_generation(name, b, a, indent="  ")
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    del ref, ours, tts
    gc.collect()
    torch.cuda.empty_cache()


def rel_err(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return ((a - b).norm() / b.norm().clamp(min=1e-12)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="released checkpoint folder (default: download from Hugging Face)")
    ap.add_argument("--data", default="data/trump", help="folder whose val.jsonl supplies the test clip and transcript")
    args = ap.parse_args()

    from from_scratch.tokenizer import BPETokenizer
    from from_scratch.weights import pretrained_path
    from transformers import LlamaTokenizerFast
    from voxcpm.model.utils import mask_multichar_chinese_tokens

    args.model = args.model or pretrained_path()
    row = json.loads((Path(args.data) / "val.jsonl").read_text(encoding="utf-8").splitlines()[0])
    clip, clip_text = row["audio"], row["text"]
    if not Path(clip).is_absolute():
        clip = str(Path(args.data) / clip)

    ours_tok = BPETokenizer(args.model)
    ref_tok = mask_multichar_chinese_tokens(LlamaTokenizerFast.from_pretrained(args.model))
    texts = [TEXT, clip_text, "你好世界，今天天气很好。", "Ça va? 🎉 $1,234.56"]
    tok_ok = all(ours_tok.encode(t) == ref_tok(t) for t in texts)

    print("Exact check: tiny random-weight model, float32", flush=True)
    check_exact(args.model, clip, clip_text)

    inp = make_inputs(clip, ours_tok.encode(clip_text))
    inp["clip_text"] = clip_text
    print("\nReal VoxCPM2 weights, bfloat16")
    print("Running the original implementation ...", flush=True)
    ref = run_reference(args.model, inp, clip)
    print("Running the from-scratch implementation ...", flush=True)
    ours = run_ours(args.model, inp, clip)

    print(f"\n{'component':28s} {'relative error':>15s}")
    print(f"{'tokenizer':28s} {'identical' if tok_ok else 'DIFFERENT':>15s}")
    for key in ["vae_encode", "vae_decode", "local_encoder", "base_lm", "base_lm_step", "residual_lm", "dit"]:
        print(f"{key:28s} {rel_err(ours[key], ref[key]):15.2e}")
    same_layout = all(torch.equal(ours["packed"][k].int(), ref["packed"][k].int()) for k in ref["packed"] if k != "audio_feats")
    print(f"{'training batch layout':28s} {'identical' if same_layout else 'DIFFERENT':>15s}")
    print(f"{'training batch audio':28s} {rel_err(ours['packed']['audio_feats'], ref['packed']['audio_feats']):15.2e}")
    for key in ["loss/diff", "loss/stop"]:
        print(f"{key:28s} ours {ours[key].item():.5f}  original {ref[key].item():.5f}")
    for name, *_ in generation_modes(clip, clip_text):
        compare_generation(name, ours["gen/" + name], ref["gen/" + name])


if __name__ == "__main__":
    main()
