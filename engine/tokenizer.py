"""Model-independent Gigatoken adapter for local Hugging Face tokenizer.json files.

The adapter deliberately does not import Transformers. It discovers cached snapshots,
or accepts an explicit snapshot/model directory. Chat-template rendering is kept
separate because Gigatoken tokenizes text; Nerona's model/session layer owns templates.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import gigatoken as gt
import numpy as np
import torch


def _default_hub() -> Path:
    env_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return Path(env_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


DEFAULT_HUB = _default_hub()


@dataclass(frozen=True)
class CachedTokenizer:
    model_id: str
    snapshot: Path
    tokenizer_json: Path


def find_cached_tokenizers(hub: Path = DEFAULT_HUB) -> list[CachedTokenizer]:
    found: list[CachedTokenizer] = []
    hub = Path(hub).expanduser()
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
        snapshot = max(candidates, key=lambda p: p.stat().st_mtime)
        refs_main = model_dir / "refs" / "main"
        if refs_main.is_file():
            commit = refs_main.read_text(encoding="utf-8").strip()
            for candidate in candidates:
                if candidate.name == commit:
                    snapshot = candidate
                    break
        model_id = model_dir.name.removeprefix("models--").replace("--", "/")
        found.append(CachedTokenizer(model_id, snapshot, snapshot / "tokenizer.json"))
    return found


class NeronaTokenizer:
    """Small stable wrapper around Gigatoken.

    ``encode`` returns a 1-D int64 NumPy array; ``encode_tensor`` returns a
    PyTorch ``[1, sequence]`` tensor. ``decode`` normalizes Gigatoken's bytes
    result to str and can optionally drop declared special tokens.

    Gigatoken's native ``Tokenizer.encode`` recognizes added/special tokens in
    the input text. It does not take an ``add_special_tokens`` flag; when the
    tokenizer's post-processor actually prepends/appends special tokens we use
    Gigatoken's own HF-compatible adapter for that behavior. Qwen3.5's
    tokenizer uses a ByteLevel post-processor (no automatic BOS/EOS), so both
    settings are equivalent there.
    """

    def __init__(self, tokenizer_json: str | Path):
        # Keep the logical snapshot path: tokenizer.json is usually a symlink
        # into HF's blob store, while tokenizer_config.json sits next to it.
        self.path = Path(tokenizer_json).expanduser().absolute()
        if not self.path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {self.path}")

        self._tokenizer = gt.Tokenizer(str(self.path))
        self.vocab_size = int(self._tokenizer.vocab_size)

        raw = json.loads(self.path.read_text(encoding="utf-8"))
        added_tokens = raw.get("added_tokens", [])
        if not isinstance(added_tokens, list):
            raise ValueError(f"Invalid added_tokens in {self.path}")
        self._added_tokens: dict[str, int] = {}
        self._special_token_ids: set[int] = set()
        for entry in added_tokens:
            content = entry.get("content")
            token_id = entry.get("id")
            if not isinstance(content, str) or not isinstance(token_id, int):
                continue
            self._added_tokens[content] = token_id
            if entry.get("special"):
                self._special_token_ids.add(token_id)

        post_processor = raw.get("post_processor")
        self._post_processor_requires_specials = post_processor is not None and (
            not isinstance(post_processor, dict) or post_processor.get("type") != "ByteLevel"
        )
        self._hf_compat = None

        config_path = self.path.with_name("tokenizer_config.json")
        config = {}
        if config_path.is_file():
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                config = loaded

        self.eos_token_id = self._resolve_named_token(config, "eos_token")
        self.bos_token_id = self._resolve_named_token(config, "bos_token")
        self.pad_token_id = self._resolve_named_token(config, "pad_token")
        self.unk_token_id = self._resolve_named_token(config, "unk_token")

    @classmethod
    def from_snapshot(cls, snapshot: str | Path) -> "NeronaTokenizer":
        return cls(Path(snapshot).expanduser() / "tokenizer.json")

    @classmethod
    def from_model_id(cls, model_id: str, hub: Path = DEFAULT_HUB) -> "NeronaTokenizer":
        matches = [m for m in find_cached_tokenizers(hub) if m.model_id == model_id]
        if not matches:
            raise FileNotFoundError(f"No cached tokenizer.json for {model_id} under {hub}")
        return cls(matches[0].tokenizer_json)

    def token_to_id(self, token: str) -> int | None:
        """Resolve one token string to its ID without adding unknown tokens."""
        if not isinstance(token, str):
            raise TypeError("token must be str")
        if token in self._added_tokens:
            return self._added_tokens[token]
        ids = self._tokenizer.encode(token)
        if len(ids) == 1:
            return int(ids[0])
        return None

    def _resolve_named_token(self, config: dict, key: str) -> int | None:
        value = config.get(key)
        if isinstance(value, dict):
            value = value.get("content")
        if not isinstance(value, str):
            return None
        return self.token_to_id(value)

    @property
    def special_token_ids(self) -> frozenset[int]:
        return frozenset(self._special_token_ids)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> np.ndarray:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if not isinstance(add_special_tokens, bool):
            raise TypeError("add_special_tokens must be bool")

        if add_special_tokens and self._post_processor_requires_specials:
            if self._hf_compat is None:
                self._hf_compat = self._tokenizer.as_hf()
            ids = self._hf_compat.encode(text, add_special_tokens=True)
            return np.asarray(ids, dtype=np.int64)

        # Native Gigatoken encode is the fast path. It already recognizes
        # special tokens embedded in the text and never adds post-processor
        # specials, matching add_special_tokens=False.
        ids = self._tokenizer.encode(text)
        return np.asarray(ids, dtype=np.int64)

    def encode_tensor(
        self, text: str, *, device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        ids = self.encode(text)
        return torch.as_tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    def decode(
        self,
        token_ids: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().reshape(-1).tolist()
        elif isinstance(token_ids, np.ndarray):
            token_ids = token_ids.reshape(-1).tolist()
        else:
            token_ids = list(token_ids)

        ids = [int(token_id) for token_id in token_ids]
        if any(token_id < 0 or token_id >= self.vocab_size for token_id in ids):
            raise ValueError(
                f"Token ID out of range for vocabulary size {self.vocab_size}"
            )
        if skip_special_tokens and self._special_token_ids:
            ids = [token_id for token_id in ids if token_id not in self._special_token_ids]
        if not ids:
            return ""

        decoded = self._tokenizer.decode(np.asarray(ids, dtype=np.int64))
        if isinstance(decoded, bytes):
            return decoded.decode("utf-8", errors="replace")
        return str(decoded)

    def incremental_decoder(self, *, skip_special_tokens: bool = False) -> "IncrementalDecoder":
        """Return a stateful decoder that emits only newly stable text."""
        return IncrementalDecoder(self, skip_special_tokens=skip_special_tokens)

    def decode_stream(
        self,
        token_ids: Sequence[int] | np.ndarray | torch.Tensor,
        *,
        skip_special_tokens: bool = False,
    ) -> Iterator[str]:
        """Decode token IDs incrementally, yielding non-empty text deltas.

        Incomplete trailing UTF-8 sequences (represented as replacement
        characters on a partial token prefix) are held back until the missing
        bytes arrive or the stream is flushed. Concatenating all yielded chunks
        equals ``decode(token_ids)`` for monotonic byte-level tokenizers such as
        Qwen's.
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().reshape(-1).tolist()
        elif isinstance(token_ids, np.ndarray):
            token_ids = token_ids.reshape(-1).tolist()

        decoder = self.incremental_decoder(skip_special_tokens=skip_special_tokens)
        for token_id in token_ids:
            piece = decoder.add(token_id)
            if piece:
                yield piece
        tail = decoder.flush()
        if tail:
            yield tail

    def __len__(self) -> int:
        return self.vocab_size


class IncrementalDecoder:
    """Incrementally decode token IDs while preserving multi-byte boundaries.

    A full decode of the accumulated prefix is used after every token, so any
    tokenizer-specific cleanup/leading-space behavior stays consistent with
    :meth:`NeronaTokenizer.decode`. Only the new suffix is returned. Trailing
    ``U+FFFD`` replacement characters are withheld because a subsequent token
    may complete the split UTF-8 sequence.
    """

    def __init__(self, tokenizer: NeronaTokenizer, *, skip_special_tokens: bool = False):
        if not hasattr(tokenizer, "decode"):
            raise TypeError("tokenizer must provide a decode() method")
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be bool")
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self._token_ids: list[int] = []
        self._emitted = ""

    @staticmethod
    def _normalize_token_id(token_id: int) -> int:
        if isinstance(token_id, torch.Tensor):
            if (
                token_id.ndim != 0
                or token_id.dtype == torch.bool
                or token_id.is_floating_point()
                or token_id.is_complex()
            ):
                raise TypeError("token_id must be an integer scalar")
            return int(token_id.item())
        if isinstance(token_id, bool) or not isinstance(token_id, np.integer | int):
            raise TypeError("token_id must be an integer")
        return int(token_id)

    @property
    def token_ids(self) -> tuple[int, ...]:
        return tuple(self._token_ids)

    @property
    def text(self) -> str:
        return self._emitted

    def add(self, token_id: int) -> str:
        """Append one token ID and return any newly stable text."""
        normalized = self._normalize_token_id(token_id)
        self._token_ids.append(normalized)
        decoded = self.tokenizer.decode(
            self._token_ids, skip_special_tokens=self.skip_special_tokens
        )
        # Hold back trailing replacement characters that may represent a
        # partially received UTF-8 byte sequence.
        return self._emit(str(decoded).rstrip("\ufffd"))

    def add_many(self, token_ids: Sequence[int] | np.ndarray | torch.Tensor) -> str:
        """Append multiple token IDs and return the concatenated new text."""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().reshape(-1).tolist()
        elif isinstance(token_ids, np.ndarray):
            token_ids = token_ids.reshape(-1).tolist()
        return "".join(self.add(token_id) for token_id in token_ids)

    def flush(self) -> str:
        """Emit any remaining decoded text (including pending replacement chars)."""
        if not self._token_ids:
            return ""
        decoded = self.tokenizer.decode(
            self._token_ids, skip_special_tokens=self.skip_special_tokens
        )
        return self._emit(str(decoded))

    def _emit(self, stable_text: str) -> str:
        if not stable_text.startswith(self._emitted):
            # Already-emitted text cannot be retracted safely. Do not duplicate
            # or corrupt output if a decoder is unexpectedly non-monotonic.
            return ""
        delta = stable_text[len(self._emitted) :]
        if delta:
            self._emitted += delta
        return delta

    def __len__(self) -> int:
        return len(self._token_ids)
