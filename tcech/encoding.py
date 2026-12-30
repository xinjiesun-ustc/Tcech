"""Frozen local encoders, with a deterministic development fallback."""

import hashlib
import math
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from zlib import crc32

import torch
from torch.nn.functional import normalize

from .features import tokens


def hashed(words, width):
    """Signed feature hashing. No fitted vocabulary, no Python hash randomization."""
    vector = [0.0] * width
    for word, count in Counter(words).items():
        n = crc32(word.encode("utf8"))
        vector[n % width] += (1 if n < 2**31 else -1) * math.log1p(count)
    return normalize(torch.tensor(vector, dtype=torch.float32), dim=0)


def snapshot_id(directory):
    """Identify a local encoder including preprocessing files, independent of its location."""
    h = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in {".json", ".txt", ".model", ".safetensors", ".spm"}:
            h.update(path.name.encode())
            h.update(path.stat().st_size.to_bytes(8, "big"))
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    h.update(chunk)
    return h.hexdigest()


class Frozen:
    """Local, offline, encoder-only model with masked mean pooling."""

    def __init__(self, directory, limit):
        from transformers import AutoModel, AutoTokenizer

        path = Path(directory).expanduser().resolve(strict=True)
        if not path.is_dir():
            raise ValueError(f"Expected a local model directory at {path}")
        opts = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), **opts)
        # Do not let a longer future submission change earlier position IDs.
        self.tokenizer.padding_side = "right"
        self.model = AutoModel.from_pretrained(str(path), use_safetensors=True, **opts).eval()
        self.model.requires_grad_(False)
        self.limit = limit
        self.snapshot_id = snapshot_id(path)

    @torch.no_grad()
    def __call__(self, texts):
        chunks = []
        for j in range(0, len(texts), 8):
            batch = self.tokenizer(
                texts[j : j + 8],
                return_tensors="pt",
                padding=True,
                max_length=self.limit,
                truncation=True,
            )
            hidden = self.model(**batch).last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            chunks.append(normalize(pooled, dim=-1))
        return torch.cat(chunks)


class Vectorizer:
    def __init__(self, width=256, code_model=None, text_model=None, limit=256):
        if width < 8 or limit < 4:
            raise ValueError("Use at least 8 hash bins and 4 token positions")
        self.width = width
        self.code = Frozen(code_model, limit) if code_model else None
        self.text = (
            self.code
            if text_model == code_model
            else (Frozen(text_model, limit) if text_model else None)
        )

    def memory(self, entries):
        descriptions = [row["text"] for row in entries]
        if self.text:
            return self.text(descriptions)
        vectors = []
        for text in descriptions:
            words = re.findall(r"\w+", text.casefold())
            pairs = [a + "_" + b for a, b in pairwise(words)]
            vectors.append(hashed(words + pairs, self.width))
        return torch.stack(vectors)

    def history(self, events):
        process = torch.stack([hashed(tokens(event), self.width) for event in events])
        if self.code is None:
            return process
        code = self.code([event["code"] for event in events])
        differences = torch.cat([torch.zeros_like(code[:1]), code[1:] - code[:-1]])
        return torch.cat([process, code, differences], dim=-1)
