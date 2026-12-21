"""Model-independent local checkpoint discovery and safetensors loading.

This module loads tensors only. Architecture construction and checkpoint-key mapping
belong to each model implementation. No Hugging Face Transformers dependency.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open


def _default_hub() -> Path:
    env_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return Path(env_cache).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


DEFAULT_HUB = _default_hub()


def read_config(snapshot_dir: str | Path) -> dict:
    """Read and validate a snapshot's ``config.json``."""
    config_path = Path(snapshot_dir) / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"config.json must contain a JSON object: {config_path}")
    return config


@dataclass(frozen=True)
class CachedCheckpoint:
    model_id: str
    snapshot: Path
    weight_files: tuple[Path, ...]
    config_path: Path | None


def _has_weight_file(snapshot: Path) -> bool:
    return any(path.is_file() for path in snapshot.glob("*.safetensors"))


def _safetensors_files(snapshot: Path) -> tuple[Path, ...]:
    """Return the snapshot's safetensors shards, validating its index if present."""
    files = tuple(sorted(path for path in snapshot.glob("*.safetensors") if path.is_file()))
    index_path = snapshot / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid safetensors index: {index_path}")
        referenced_names = sorted(set(weight_map.values()))
        missing = [name for name in referenced_names if not (snapshot / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Safetensors index {index_path} references missing shard(s): {missing}"
            )
        referenced = {snapshot / name for name in referenced_names}
        # Include every physical shard. Extra shards are still scanned and duplicate
        # keys are rejected by load_safetensors rather than silently ignored.
        return tuple(sorted(set(files) | referenced))
    return files


def _select_candidate(candidates: list[CachedCheckpoint], refs_main: Path) -> CachedCheckpoint:
    if refs_main.is_file():
        commit = refs_main.read_text(encoding="utf-8").strip()
        for candidate in candidates:
            if candidate.snapshot.name == commit:
                return candidate
    return max(candidates, key=lambda candidate: candidate.snapshot.stat().st_mtime)


def find_cached_checkpoints(hub: Path = DEFAULT_HUB) -> list[CachedCheckpoint]:
    """Discover cached Hugging Face model snapshots containing safetensors weights."""
    found: list[CachedCheckpoint] = []
    hub = Path(hub).expanduser()
    if not hub.exists():
        return found

    for model_dir in sorted(hub.glob("models--*")):
        snapshots_dir = model_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        model_id = model_dir.name.removeprefix("models--").replace("--", "/")
        candidates: list[CachedCheckpoint] = []
        for snapshot in snapshots_dir.iterdir():
            if not snapshot.is_dir() or not _has_weight_file(snapshot):
                continue
            weight_files = tuple(
                sorted(path for path in snapshot.glob("*.safetensors") if path.is_file())
            )
            config_path = snapshot / "config.json"
            candidates.append(
                CachedCheckpoint(
                    model_id=model_id,
                    snapshot=snapshot,
                    weight_files=weight_files,
                    config_path=config_path if config_path.is_file() else None,
                )
            )
        if candidates:
            found.append(_select_candidate(candidates, model_dir / "refs" / "main"))
    return found


def resolve_snapshot(model: str | Path, hub: Path = DEFAULT_HUB) -> Path:
    """Resolve a local snapshot directory or a cached Hugging Face model ID."""
    path = Path(model).expanduser()
    if path.is_dir():
        snapshot = path.resolve()
    else:
        if path.exists():
            raise NotADirectoryError(f"Model path is not a directory: {path}")
        matches = [x for x in find_cached_checkpoints(hub) if x.model_id == str(model)]
        if not matches:
            raise FileNotFoundError(f"No cached safetensors checkpoint found for {model!r}")
        snapshot = matches[0].snapshot
    if not _safetensors_files(snapshot):
        raise FileNotFoundError(f"No .safetensors files in {snapshot}")
    return snapshot


def load_safetensors(
    model: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    hub: Path = DEFAULT_HUB,
    on_tensor: Callable[[str, torch.Tensor], None] | None = None,
    preserve_dtype: Callable[[str, torch.Tensor], bool] | None = None,
    key_filter: Callable[[str], bool] | None = None,
    max_memory_bytes: int | None = None,
) -> dict[str, torch.Tensor]:
    """Load all shards into a state-dict-like mapping.

    ``dtype`` casts floating-point checkpoint tensors unless ``preserve_dtype``
    returns True for that key/tensor (useful for parameters intentionally stored
    in float32, such as recurrence decay logs). Integer tensors keep their dtype.

    ``key_filter`` is an optional architecture-specific predicate supplied by
    the caller (for example to skip a vision tower). Keys rejected by it are not
    converted or moved to the target device. Duplicate keys across shards are
    still rejected before filtering.

    ``on_tensor``, when provided, receives each converted tensor and avoids
    retaining the complete checkpoint in this function's returned dictionary. In
    that mode an empty dict is returned. Duplicate keys across shards are always
    rejected.

    ``max_memory_bytes``, when provided, caps the cumulative target storage of
    accepted tensors. The check happens before each tensor is moved to the target
    device, and raises ``MemoryError`` if the next tensor would exceed the cap.
    Filtered-out keys do not count toward the cap.
    """
    snapshot = resolve_snapshot(model, hub)
    shards = _safetensors_files(snapshot)
    if not shards:
        raise FileNotFoundError(f"No .safetensors files in {snapshot}")

    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
        if target.index is not None and target.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {target.index} is invalid; "
                f"found {torch.cuda.device_count()} device(s)"
            )
    if dtype is not None and not isinstance(dtype, torch.dtype):
        raise TypeError(f"dtype must be a torch.dtype or None, got {type(dtype).__name__}")
    if preserve_dtype is not None and not callable(preserve_dtype):
        raise TypeError("preserve_dtype must be callable or None")
    if key_filter is not None and not callable(key_filter):
        raise TypeError("key_filter must be callable or None")
    if max_memory_bytes is not None:
        if isinstance(max_memory_bytes, bool) or not isinstance(max_memory_bytes, int):
            raise TypeError("max_memory_bytes must be an integer or None")
        if max_memory_bytes < 0:
            raise ValueError("max_memory_bytes must be >= 0")

    state: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    loaded_bytes = 0
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if key in seen:
                    raise KeyError(f"Duplicate tensor key across shards: {key}")
                seen.add(key)
                if key_filter is not None and not key_filter(key):
                    continue

                tensor = tensors.get_tensor(key)
                if (
                    dtype is not None
                    and tensor.is_floating_point()
                    and (preserve_dtype is None or not preserve_dtype(key, tensor))
                ):
                    tensor = tensor.to(dtype=dtype)
                tensor_bytes = tensor.numel() * tensor.element_size()
                if (
                    max_memory_bytes is not None
                    and loaded_bytes + tensor_bytes > max_memory_bytes
                ):
                    raise MemoryError(
                        "Checkpoint exceeds available memory budget: "
                        f"loading {key!r} requires at least "
                        f"{loaded_bytes + tensor_bytes:,} bytes, but the budget "
                        f"allows {max_memory_bytes:,} bytes"
                    )
                loaded_bytes += tensor_bytes
                tensor = tensor.to(device=target)

                if on_tensor is not None:
                    on_tensor(key, tensor)
                else:
                    state[key] = tensor

    return state
