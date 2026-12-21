"""Model-independent local checkpoint discovery and safetensors loading.

This module loads tensors only. Architecture construction and checkpoint-key mapping
belong to each model implementation. No Hugging Face Transformers dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import torch
from safetensors import safe_open


DEFAULT_HUB = Path.home() / ".cache" / "huggingface" / "hub"


@dataclass(frozen=True)
class CachedCheckpoint:
    model_id: str
    snapshot: Path
    weight_files: tuple[Path, ...]
    config_path: Path | None


def find_cached_checkpoints(hub: Path = DEFAULT_HUB) -> list[CachedCheckpoint]:
    found: list[CachedCheckpoint] = []
    if not hub.exists():
        return found

    for model_dir in sorted(hub.glob("models--*")):
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        candidates: list[CachedCheckpoint] = []
        for snapshot in snapshots_dir.iterdir():
            if not snapshot.is_dir():
                continue
            weight_files = tuple(sorted(snapshot.glob("*.safetensors")))
            if weight_files:
                config = snapshot / "config.json"
                candidates.append(CachedCheckpoint(
                    model_dir.name.removeprefix("models--").replace("--", "/"),
                    snapshot, weight_files, config if config.is_file() else None
                ))
        if candidates:
            found.append(max(candidates, key=lambda x: x.snapshot.stat().st_mtime))
    return found


def resolve_snapshot(model: str | Path, hub: Path = DEFAULT_HUB) -> Path:
    """Resolve a local snapshot path or a cached Hugging Face model ID."""
    path = Path(model).expanduser()
    if path.is_dir():
        snapshot = path.resolve()
    else:
        matches = [x for x in find_cached_checkpoints(hub) if x.model_id == str(model)]
        if not matches:
            raise FileNotFoundError(f"No cached safetensors checkpoint found for {model!r}")
        snapshot = matches[0].snapshot
    if not list(snapshot.glob("*.safetensors")):
        raise FileNotFoundError(f"No .safetensors files in {snapshot}")
    return snapshot


def load_safetensors(
    model: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    hub: Path = DEFAULT_HUB,
    on_tensor: Callable[[str, torch.Tensor], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Load all shards into a state-dict-like mapping.

    `on_tensor`, when provided, receives each converted tensor and avoids retaining
    the complete checkpoint in this function's returned dictionary. In that mode
    an empty dict is returned. This callback is useful for custom shard streaming.
    """
    snapshot = resolve_snapshot(model, hub)
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")

    state: dict[str, torch.Tensor] = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                tensor = tensors.get_tensor(key)
                if dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(dtype=dtype)
                tensor = tensor.to(device=target)
                if on_tensor is None:
                    if key in state:
                        raise KeyError(f"Duplicate tensor key across shards: {key}")
