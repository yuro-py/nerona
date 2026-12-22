"""Contiguous full-tensor KV cache used by baseline and contiguous-radix modes."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from engine.cache.base import KVCache


@dataclass(frozen=True)
class ContiguousCacheSnapshot:
    """Immutable view of a contiguous KV cache.

    ``ContiguousKVCache.update`` never mutates old tensors in place (it
    concatenates into new tensors), so retaining references is safe and avoids
    a full KV copy when inserting radix snapshots.  Restored caches likewise
    share the snapshot tensors until their next update allocates a new tensor.
    """

    layers: dict[int, tuple[torch.Tensor, torch.Tensor]]
    seq_len: int

    def restore(self) -> ContiguousKVCache:
        cache = ContiguousKVCache()
        cache._layers = dict(self.layers)
        return cache

    def release(self) -> None:
        # Snapshot holds only ordinary tensor references; dropping the snapshot
        # releases them through normal Python refcounting.
        return None


class ContiguousKVCache(KVCache):
    """Simple reference cache backing a model when PagedAttention is disabled."""

    def __init__(self) -> None:
        self._layers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
            raise ValueError(
                "KVCache.update expects matching 4-D key/value tensors "
                "[batch, kv_heads, seq, head_dim]"
            )
        cached = self._layers.get(layer_idx)
        if cached is not None:
            key = torch.cat((cached[0], key), dim=2)
            value = torch.cat((cached[1], value), dim=2)
        self._layers[layer_idx] = (key, value)
        return key, value

    def materialize(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._layers.get(layer_idx)
        if cached is None:
            raise KeyError(f"layer {layer_idx} has not been cached")
        return cached

    def reset(self) -> None:
        self._layers.clear()

    def release(self) -> None:
        self._layers.clear()

    @property
    def seq_len(self) -> int:
        if not self._layers:
            return 0
        return max(key.shape[2] for key, _ in self._layers.values())

    def snapshot(self) -> ContiguousCacheSnapshot:
        return ContiguousCacheSnapshot(
            layers=dict(self._layers),
            seq_len=self.seq_len,
        )

    def restore(self, snapshot: ContiguousCacheSnapshot) -> ContiguousKVCache:
        if not isinstance(snapshot, ContiguousCacheSnapshot):
            raise TypeError(
                "ContiguousKVCache.restore expects ContiguousCacheSnapshot, "
                f"got {type(snapshot).__name__}"
            )
        return snapshot.restore()

    def clone(self) -> ContiguousKVCache:
        clone = ContiguousKVCache()
        clone._layers = {
            layer_idx: (key.clone(), value.clone())
            for layer_idx, (key, value) in self._layers.items()
        }
        return clone
