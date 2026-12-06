"""Byte-pair-encoding tokenizer, reading the vocabulary and merge rules from tokenizer.json.

VoxCPM2 uses the MiniCPM-4 (Llama-style SentencePiece) tokenizer:
  0. Special-token strings such as "<|audio_start|>" map straight to their ids; the text
     between them is tokenized piece by piece as below.
  1. Every space becomes "▁", and a "▁" is put in front unless the text already starts with one.
  2. The text is split into single characters. A character missing from the vocabulary is
     replaced by its UTF-8 bytes, as tokens like <0xE2> ("byte fallback").
  3. Adjacent pieces are merged repeatedly, always taking the pair whose merge rule was learned
     earliest (lowest rank), until no learned rule applies.
VoxCPM2 adds one twist: multi-character Chinese tokens are split back into single characters,
because the model was trained on one token per Chinese character.
"""

import json
import re
from pathlib import Path


class BPETokenizer:
    audio_start = 101  # <|audio_start|>: the LM should start producing audio
    audio_end = 102
    ref_audio_start = 103  # brackets a reference clip used for voice cloning
    ref_audio_end = 104

    def __init__(self, path):
        data = json.loads((Path(path) / "tokenizer.json").read_text(encoding="utf-8"))
        model = data["model"]
        self.vocab = model["vocab"]
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        self.merge_rank = {pair: rank for rank, pair in enumerate(merges)}
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.special = {tok["content"]: tok["id"] for tok in data.get("added_tokens", [])}
        config = Path(path) / "tokenizer_config.json"
        if config.exists():
            added = json.loads(config.read_text(encoding="utf-8")).get("added_tokens_decoder", {})
            self.special.update({tok["content"]: int(i) for i, tok in added.items()})
        # Ids come from the files. (transformers 5.x re-adds the two audio-prompt markers at
        # 73440-73441 and shifts the chat tokens to 73442-73449, past the end of the embedding table;
        # those strings never occur in speech text, so only they differ from the reference.)
        self.id_to_token.update({i: t for t, i in self.special.items()})
        # Longest first, so a special token that contains another one wins.
        self.special_pattern = re.compile("(" + "|".join(re.escape(t) for t in sorted(self.special, key=len, reverse=True)) + ")")
        self.unk_id = self.vocab.get(model.get("unk_token") or "<unk>", 0)
        self.chinese_multichar = {t for t in self.vocab if len(t) >= 2 and all("一" <= c <= "鿿" for c in t)}

    def _to_pieces(self, text):
        if not text:
            return []
        # The leading "▁" marks a word start, unless the text already starts with one.
        text = text.replace(" ", "▁")
        if not text.startswith("▁"):
            text = "▁" + text
        pieces = []
        for ch in text:
            if ch in self.vocab:
                pieces.append(ch)
            else:
                pieces.extend(f"<0x{b:02X}>" for b in ch.encode("utf-8"))
        return pieces

    def _merge(self, pieces):
        while len(pieces) > 1:
            ranks = [self.merge_rank.get(pair, float("inf")) for pair in zip(pieces, pieces[1:])]
            best = min(ranks)
            if best == float("inf"):
                break
            pair = (pieces[ranks.index(best)], pieces[ranks.index(best) + 1])
            merged, i = [], 0
            while i < len(pieces):  # merge every occurrence of the best pair, left to right
                if i < len(pieces) - 1 and (pieces[i], pieces[i + 1]) == pair:
                    merged.append(pieces[i] + pieces[i + 1])
                    i += 2
                else:
                    merged.append(pieces[i])
                    i += 1
            pieces = merged
        return pieces

    def tokenize(self, text):
        out = []
        for segment in self.special_pattern.split(text):
            if segment in self.special:
                out.append(segment)
                continue
            for piece in self._merge(self._to_pieces(segment)):
                clean = piece.replace("▁", "")
                out.extend(list(clean) if clean in self.chinese_multichar else [piece])
        return out

    def encode(self, text):
        """Text -> token ids. No <s> is added; VoxCPM2 never uses one."""
        return [self.special[t] if t in self.special else self.vocab.get(t, self.unk_id) for t in self.tokenize(text)]

    def decode(self, ids):
        raw = bytearray()
        for i in ids:
            tok = self.id_to_token.get(i, "")
            if tok.startswith("<0x") and tok.endswith(">") and len(tok) == 6:
                raw.append(int(tok[3:5], 16))
            else:
                raw.extend(tok.replace("▁", " ").encode("utf-8"))
        return raw.decode("utf-8", errors="replace").removeprefix(" ")
