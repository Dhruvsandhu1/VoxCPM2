"""Text-to-speech with the from-scratch implementation.

    python -m from_scratch.generate --text "Hello there."
    python -m from_scratch.generate --text "..." --lora checkpoints/trump_lora/step_0001000
    python -m from_scratch.generate --text "..." --reference data/trump/clips/Trump_WEF_2018_0009.wav
    python -m from_scratch.generate --text "..." --model checkpoints/scratch/latest   # a model from train.py

Without --model/--assets the released VoxCPM2 weights are downloaded from Hugging Face.
"""

import argparse
import time

import soundfile as sf
import torch

from .config import load_config
from .pipeline import TTS
from .tokenizer import BPETokenizer
from .weights import load_model, load_vae, pretrained_path

parser = argparse.ArgumentParser()
parser.add_argument("--text", required=True)
parser.add_argument("--output", default="from_scratch_output.wav")
parser.add_argument("--model", default=None, help="folder with config.json + model.safetensors (default: released weights)")
parser.add_argument("--assets", default=None, help="folder with tokenizer.json + audiovae.pth (default: released weights)")
parser.add_argument("--lora", default=None, help="LoRA checkpoint folder to merge into the weights")
parser.add_argument("--reference", default=None, help="clip of the voice to clone")
parser.add_argument("--prompt-wav", default=None, help="audio to continue from (needs --prompt-text)")
parser.add_argument("--prompt-text", default=None, help="transcript of --prompt-wav")
parser.add_argument("--steps", type=int, default=10, help="flow-matching steps per patch")
parser.add_argument("--cfg", type=float, default=2.0, help="classifier-free guidance strength")
parser.add_argument("--seed", type=int, default=None)
args = parser.parse_args()
if args.model is None or args.assets is None:
    released = pretrained_path()
    args.model = args.model or released
    args.assets = args.assets or released

device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = load_config(args.model)
tts = TTS(load_model(args.model, cfg, device, lora_dir=args.lora), load_vae(args.assets, cfg, device), BPETokenizer(args.assets), device)

start = time.perf_counter()
wav = tts.generate(args.text, args.reference, args.prompt_wav, args.prompt_text, args.steps, args.cfg, args.seed)
elapsed = time.perf_counter() - start
sf.write(args.output, wav, tts.sample_rate)
duration = len(wav) / tts.sample_rate
print(f"Saved {args.output} ({duration:.1f}s of audio in {elapsed:.1f}s, RTF {elapsed / duration:.2f})")
