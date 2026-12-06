# VoxCPM2 from scratch

A complete reimplementation of [VoxCPM2](https://github.com/OpenBMB/VoxCPM), a 2B-parameter
text-to-speech model, in about 1,200 lines of plain PyTorch (plus about 500 lines of scripts to
generate, train and verify). The tokenizer, attention, rotary embeddings, audio VAE, diffusion
transformer, flow-matching loss, stop loss and generation loop are all written out here, with no
model code imported from the original package or Hugging Face.

It loads the released weights unchanged, and `verify.py` checks it against the original code.

## How VoxCPM2 works

Most TTS models turn audio into discrete tokens and predict them like words. VoxCPM2 doesn't:
it predicts **continuous** audio latents, one *patch* of 4 latent frames (160 ms) per step,
using a small diffusion model at every step.

```
text ──BPE──> token embeddings ─┐
                                ├─> base_lm (28-layer transformer, causal)
audio patches ─> LocalEncoder ──┘        │
                                         ├─ FSQ bottleneck ──> "what to say"   ─┐
                                         │                                     ├─> LocalDiT ─> next patch
                                         └─> residual_lm (8 layers) ─> "how it sounds" ┘     (flow matching,
                                                                                               10 Euler steps)
next patch ─> LocalEncoder ─> fed back in ... until the stop head says "done"
patches ─> AudioVAE decoder ─> 48 kHz waveform
```

| Piece | Size | Job |
|---|---|---|
| Tokenizer | 73k BPE tokens | text -> ids |
| AudioVAE | 94M parameters | 16 kHz audio <-> 25 latent frames/s, decoder outputs 48 kHz |
| LocalEncoder | 12 layers, 1024 | one patch -> one embedding |
| base_lm | 28 layers, 2048 | text-semantic LM: plans the content |
| FSQ | 512 channels x 19 levels | bottleneck that keeps base_lm semantic |
| residual_lm | 8 layers, 2048 | adds acoustic detail: timbre, prosody |
| LocalDiT | 12 layers, 1024 | velocity network for flow matching |
| Stop head | 2-way classifier | decides when speech ends |

## Reading order

1. [config.py](config.py): every hyperparameter, read from the checkpoint's `config.json`.
2. [tokenizer.py](tokenizer.py): byte-pair encoding with byte fallback.
3. [transformer.py](transformer.py): RMSNorm, RoPE, grouped-query attention as explicit
   `softmax(QK^T / sqrt(d)) V`, SwiGLU, KV cache. Used four times in the model.
4. [audio_vae.py](audio_vae.py): causal convolutions, Snake activation, encoder/decoder,
   sample-rate conditioning.
5. [diffusion.py](diffusion.py): local encoder, DiT, flow-matching sampler (sway sampling,
   classifier-free guidance, CFG-Zero*) and **the flow-matching loss**.
6. [model.py](model.py): how the pieces connect; **the training forward pass** (diffusion
   loss + stop loss) and **the generation loop**.
7. [pipeline.py](pipeline.py): prompt layouts for zero-shot, voice cloning and continuation;
   training-example packing.
8. [weights.py](weights.py): loading the checkpoint, folding weight norm, merging LoRA.

## The two losses

**Flow matching** (`FlowMatching.loss`): for each target patch `x1`, draw noise `z` and a time
`t` (logit-normal around 0.4), form `x_t = (1 - t) x1 + t z`, and train the DiT to predict the
velocity `z - x1` with mean-squared error. 10% of the time the LM conditioning is zeroed, so the
same network also learns the unconditional velocity that classifier-free guidance needs.

**Stop** (`VoxCPM2.forward`): cross-entropy on a 2-way classifier at every audio position,
labelled 1 only at the last patch.

Both are computed with teacher forcing: the whole sequence goes through the LMs at once, and
each position predicts its patch from the positions before it.

## Setup

The code is a Python package named `from_scratch`. Clone it into a checkout of the original
VoxCPM repository, so that `verify.py` can import the original code from `src/voxcpm`:

```bash
git clone https://github.com/OpenBMB/VoxCPM.git
cd VoxCPM
git clone https://github.com/Dhruvsandhu1/VoxCPM.git from_scratch

pip install torch safetensors librosa soundfile huggingface_hub   # enough for generate and train
pip install -e .                                                  # the original package, for verify
```

Run every command below from the `VoxCPM` folder. On first use the released weights (about
5 GB) are downloaded from [Hugging Face](https://huggingface.co/openbmb/VoxCPM2) and cached.
Pass `--model` to use a local copy instead.

## Running it

```bash
# Speech with the released weights
python -m from_scratch.generate --text "Hello from a model built from scratch."
python -m from_scratch.generate --text "..." --reference path/to/voice.wav        # clone a voice
python -m from_scratch.generate --text "..." --prompt-wav clip.wav --prompt-text "what the clip says"   # continue a recording
python -m from_scratch.generate --text "..." --lora checkpoints/trump_lora/step_0001000

# Compare every component with the original implementation (a few minutes on an 8 GB GPU)
python -m from_scratch.verify --data data/trump

# Train a small VoxCPM2 from random weights (only the VAE is pretrained)
python -m from_scratch.train --size small --data data/trump
python -m from_scratch.generate --text "..." --model checkpoints/scratch/latest
```

`--lora` merges a LoRA trained with the original VoxCPM fine-tuning tools: a folder with
`lora_config.json` and `lora_weights.safetensors`.

## Training data

`train.py` and `verify.py` read a folder of 16 kHz clips with a `train.jsonl` and a `val.jsonl`
manifest, one `{"audio": "clips/x.wav", "text": "transcript"}` per line. `verify.py` only uses
the first clip in `val.jsonl`, so any folder in that format works.

The runs here used [Trump speeches: audio and word transcription](https://www.kaggle.com/datasets/etaifour/trump-speeches-audio-and-word-transcription)
from Kaggle, cut at pauses between words into 1,457 clips of 3-12 s (2.71 hours of one speaker).
The audio isn't included in this repository; download it from Kaggle under its terms. The
script that cuts the clips isn't included either.

Voice cloning a real person is easy to misuse. Use it for research and learning, and don't use
it to impersonate anyone or mislead listeners.

## How close is it to the original?

`verify.py` runs both implementations on identical inputs. These are the results of one run
(RTX 4060 Laptop GPU, VoxCPM2 revision `7936080`).

**Tiny random model, float32:** this tests the maths without rounding noise. The diffusion and
stop losses match to 7 decimal places. Generated audio matches end to end (prompt building, VAE
encoding, generation, decoding) to a relative error below 1e-6 in all three modes: zero-shot,
voice cloning and continuation.

**Tokenizer:** `verify.py` checks four strings. In a separate test, the ids were identical to the
original tokenizer on 20,000 random strings mixing Latin, Cyrillic, Chinese, Japanese, emoji,
whitespace and punctuation. The one deliberate difference: when chat markers such as
`<|im_end|>` are typed into the text, this tokenizer uses the ids in the tokenizer files.
transformers 5.x shifts those ids by two, which pushes two of them past the end of the
embedding table.

**Real weights, bfloat16:**

| Component | Relative error |
|---|---|
| VAE encode / decode | 0.014% / 0.087% |
| LocalEncoder | 0.52% |
| base_lm / base_lm with KV cache | 2.3% / 2.2% |
| residual_lm | 1.7% |
| DiT | 1.6% |
| Training batch layout | identical |
| Diffusion loss / stop loss | 0.68359 / 0.00891 in both |

This attention is plain matrix maths, while the original uses PyTorch's fused attention kernel,
and bf16 keeps only about 3 significant digits, so the two round differently. In autoregressive
generation these differences accumulate. With the same seed the output is similar but not
bit-identical (26-34% relative error on the waveform), and the stop decision can land one patch
(160 ms) earlier or later: 26 vs 27 patches in continuation mode.

## Limits

- **Speed:** written for readability, not speed. On an RTX 4060 Laptop GPU it runs at a
  real-time factor of about 1.8 (4.2 s of audio in 7.4 s). The original package reports a
  real-time factor of about 0.3 on an RTX 4090.
- **Audio VAE:** it is reimplemented, but its training (adversarial and mel-spectrogram losses)
  isn't part of the released code, so `train.py` uses the pretrained VAE.
- **Not included:** streaming playback and the denoiser.
- **Training data:** `train.py` on 2.7 hours of one speaker shows the losses at work, but it
  won't learn to read. The released model was trained on over 2 million hours.

## License

Apache-2.0, see [LICENSE](LICENSE). VoxCPM2 is by [OpenBMB](https://github.com/OpenBMB/VoxCPM)
and is also released under Apache-2.0. This is an independent reimplementation: it contains
neither VoxCPM's code nor its weights.
