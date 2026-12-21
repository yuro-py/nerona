"""Model-independent Gigatoken adapter for local Hugging Face tokenizer.json files.

The adapter deliberately does not import Transformers. It discovers cached snapshots,
or accepts an explicit snapshot/model directory. Chat-template rendering is kept
separate because Gigatoken tokenizes text; Nerona's model/session layer owns templates.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import gigatoken as gt
import numpy as np
import torch


DEFAULT_HUB = Path.home() / ".cache" / "huggingface" / "hub"


@dataclass(frozen=True)
class CachedTokenizer:
    model_id: str
    snapshot: Path
    tokenizer_json: Path


def find_cached_tokenizers(hub: Path = DEFAULT_HUB) -> list[CachedTokenizer]:
    found: list[CachedTokenizer] = []
    if not hub.exists():
        return found

    for model_dir in sorted(hub.glob("models--*")):
        snapshots = model_dir / "snapshots"
        if not snapshots.is_dir():
            continue
        candidates = [
            p for p in snapshots.iterdir()
            if p.is_dir() and (p / "tokenizer.json").is_file()
        ]
        if not candidates:
            continue
        # Prefer the most recently modified snapshot, matching the supplied example.
        snapshot = max(candidates, key=lambda p: p.stat().st_mtime)
        model_id = model_dir.name.removeprefix("models--").replace("--", "/")
        found.append(CachedTokenizer(model_id, snapshot, snapshot / "tokenizer.json"))
    return found


class NeronaTokenizer:
    """Small stable wrapper around Gigatoken.

    `encode` returns a 1-D int64 NumPy array; `encode_tensor` returns a PyTorch
    [1, sequence] tensor. `decode` normalizes Gigatoken's bytes result to str.
    """

    def __init__(self, tokenizer_json: str | Path):
        self.path = Path(tokenizer_json).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {self.path}")
        self._tokenizer = gt.Tokenizer(str(self.path))
        self.vocab_size = int(self._tokenizer.vocab_size)

    @classmethod
    def from_snapshot(cls, snapshot: str | Path) -> "NeronaTokenizer":
        return cls(Path(snapshot).expanduser() / "tokenizer.json")

    @classmethod
    def from_model_id(cls, model_id: str, hub: Path = DEFAULT_HUB) -> "NeronaTokenizer":
        matches = [m for m in find_cached_tokenizers(hub) if m.model_id == model_id]
        if not matches:
            raise FileNotFoundError(f"No cached tokenizer.json for {model_id} under {hub}")
        return cls(matches[0].tokenizer_json)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> np.ndarray:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        # Gigatoken's API, as used in the supplied test file, returns NumPy IDs.
        ids = self._tokenizer.encode(text)
        ids = np.asarray(ids, dtype=np.int64)
        return ids

    def encode_tensor(
        self, text: str, *, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        ids = self.encode(text)
        return torch.as_tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    def decode(self, token_ids: Sequence[int] | np.ndarray | torch.Tensor) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().reshape(-1).tolist()
        elif isinstance(token_ids, np.ndarray):
            token_ids = token_ids.reshape(-1).tolist()
        else:
            token_ids = list(token_ids)
        decoded = self._tokenizer.decode(np.asarray(token_ids, dtype=np.int64))
        if isinstance(decoded, bytes):
            return decoded.decode("utf-8", errors="replace")
        return str(decoded)

    def __len__(self) -> int:
        return self.vocab_size
