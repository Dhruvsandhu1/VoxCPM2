"""Train a small VoxCPM2 from random weights on data/trump, using the from-scratch code.

Only the audio VAE is pretrained (it is the fixed "audio tokenizer"; its training code isn't
released). Everything else -- embeddings, both LMs, FSQ, the local encoder, the DiT and the
stop head -- starts from random numbers and learns from the two losses in model.py.

    python -m from_scratch.train                      # ~80M parameters
    python -m from_scratch.train --size tiny --steps 2000

Checkpoints go to checkpoints/scratch/ (re-running resumes from latest/). Every --sample-every
steps a test sentence is synthesised to checkpoints/scratch/samples/ so you can hear progress.
Expect babble that slowly takes on the voice; 2.7 hours of one speaker is far too little for
a model to learn to read from nothing (the released model saw millions of hours).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import soundfile as sf
import torch
from safetensors.torch import save_file, load_file

from .config import load_config
from .pipeline import TTS, collate, pack_training_example
from .tokenizer import BPETokenizer
from .weights import build_model, load_vae, pretrained_path

SIZES = {  # (lm hidden, lm layers, residual layers, local hidden, local layers)
    "tiny": (256, 4, 2, 128, 2),
    "small": (512, 8, 4, 256, 4),
    "base": (1024, 12, 6, 512, 6),
}


def make_config(size, out_dir, pretrained):
    """Shrink the released config.json to a trainable size and save it next to the checkpoints."""
    raw = json.loads((Path(pretrained) / "config.json").read_text(encoding="utf-8"))
    lm_h, lm_n, res_n, loc_h, loc_n = SIZES[size]
    head = 64
    raw["lm_config"].update(
        hidden_size=lm_h, intermediate_size=3 * lm_h, num_attention_heads=lm_h // head,
        num_key_value_heads=2, num_hidden_layers=lm_n, kv_channels=head, max_position_embeddings=4096,
    )
    # Plain RoPE: the LongRoPE factors in config.json are tuned for 128-dim heads and 32k contexts.
    raw["lm_config"]["rope_scaling"].update(short_factor=[], long_factor=[], original_max_position_embeddings=4096)
    raw["residual_lm_num_layers"] = res_n
    for key in ("encoder_config", "dit_config"):
        raw[key].update(hidden_dim=loc_h, ffn_dim=3 * loc_h, num_heads=loc_h // head, num_layers=loc_n, kv_channels=head)
    raw["scalar_quantization_latent_dim"] = lm_h // 4
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return load_config(out_dir)


def init_weights(model):
    """Small random weights (std 0.02), the usual transformer initialisation."""
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            torch.nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                torch.nn.init.zeros_(module.bias)


def load_dataset(manifest, tokenizer, vae, device, cache_path):
    """(text ids, VAE latents) for every clip; the latents are cached because encoding is slow-ish."""
    rows = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    cache = torch.load(cache_path) if cache_path.exists() else {}
    base = Path(manifest).parent
    examples = []
    for row in rows:
        audio = str(base / row["audio"])
        if audio not in cache:
            import librosa

            wav = torch.from_numpy(librosa.load(audio, sr=vae.cfg.sample_rate, mono=True)[0])
            wav = torch.nn.functional.pad(wav, (0, -wav.numel() % (4 * vae.hop_length)))  # whole patches, like the reference
            with torch.no_grad():
                cache[audio] = vae.encode(wav.unsqueeze(0).to(device))[0].T.cpu()  # (frames, 64)
        examples.append(pack_training_example(tokenizer.encode(row["text"]), cache[audio]))
    torch.save(cache, cache_path)
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=SIZES, default="small")
    ap.add_argument("--data", default="data/trump")
    ap.add_argument("--out", default="checkpoints/scratch")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--sample-every", type=int, default=2000)
    ap.add_argument("--sample-text", default="We are going to make this country great again.")
    args = ap.parse_args()

    device = "cuda"
    out = Path(args.out)
    pretrained = pretrained_path()  # the tokenizer, the VAE and the config to shrink
    tokenizer = BPETokenizer(pretrained)
    vae = load_vae(pretrained, load_config(pretrained), device)

    latest = out / "latest"
    resuming = (latest / "model.safetensors").exists()
    cfg = load_config(out) if resuming else make_config(args.size, out, pretrained)
    model = build_model(cfg, device, torch.float32)
    init_weights(model)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    print("Encoding clips with the VAE (cached after the first run) ...")
    cache = Path(args.data) / "latents_cache.pt"
    train = load_dataset(Path(args.data) / "train.jsonl", tokenizer, vae, device, cache)
    val = load_dataset(Path(args.data) / "val.jsonl", tokenizer, vae, device, cache)
    print(f"{len(train)} training / {len(val)} validation clips")

    # Weight decay on matrices only; shrinking norm gains and biases towards 0 would just hurt.
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": matrices, "weight_decay": 0.01}, {"params": others, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95)
    )

    def lr_at(step):  # linear warmup, then cosine decay to 10%
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    step = 0
    if resuming:
        model.load_state_dict(load_file(str(latest / "model.safetensors"), device=device))
        state = torch.load(latest / "train_state.pt", map_location=device)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        print(f"Resumed from step {step}")

    def batches():
        while True:
            random.shuffle(train)
            for i in range(0, len(train) - args.batch_size + 1, args.batch_size):
                yield collate(train[i : i + args.batch_size])

    def run(batch):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses = model(**batch)
        return losses["loss/diff"] + losses["loss/stop"], losses

    def save():
        latest.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(latest / "model.safetensors"))
        (latest / "config.json").write_text((out / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step}, latest / "train_state.pt")

    data = batches()
    model.train()
    t0 = time.perf_counter()
    try:
        while step < args.steps:
            loss, parts = run(next(data))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % args.log_every == 0:
                print(
                    f"step {step:6d}  diff {parts['loss/diff'].item():.4f}  stop {parts['loss/stop'].item():.4f}  "
                    f"grad {grad_norm.item():.2f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                    f"{(time.perf_counter() - t0) / args.log_every:.2f}s/step",
                    flush=True,
                )
                t0 = time.perf_counter()

            if step % args.eval_every == 0:
                model.eval()
                # fork_rng: evaluation and samples use fixed seeds without resetting the training noise stream.
                with torch.no_grad(), torch.random.fork_rng(devices=[device]):
                    torch.manual_seed(0)  # same noise every evaluation, so the numbers are comparable
                    totals = [run(collate(val[i : i + args.batch_size]))[1] for i in range(0, len(val), args.batch_size)]
                diff = sum(t["loss/diff"].item() for t in totals) / len(totals)
                stop = sum(t["loss/stop"].item() for t in totals) / len(totals)
                print(f"  validation  diff {diff:.4f}  stop {stop:.4f}", flush=True)
                save()
                model.train()

            if step % args.sample_every == 0:
                model.eval()
                with torch.random.fork_rng(devices=[device]):
                    wav = TTS(model, vae, tokenizer, device).generate(args.sample_text, seed=0, retries=1)
                (out / "samples").mkdir(exist_ok=True)
                sf.write(out / "samples" / f"step_{step:06d}.wav", wav, vae.cfg.out_sample_rate)
                print(f"  sample: {out / 'samples' / f'step_{step:06d}.wav'} ({len(wav) / vae.cfg.out_sample_rate:.1f}s)", flush=True)
                model.train()
    except KeyboardInterrupt:
        print("Stopping")
    save()
    print(f"Saved {latest}")


if __name__ == "__main__":
    main()
