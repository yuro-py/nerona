"""Architecture-independent interfaces for attention cache backends.

PagedAttention and RadixAttention are different concerns:

* PagedAttention manages KV-cache block allocation and access. It implements
  :class:`KVCache`, which the attention layer calls to append new keys/values
  and retrieve the full keys/values for its layer.
* RadixAttention manages prefix-tree based prefix caching of token sequences
  and their opaque model state (KV, recurrent and convolution state). It
  implements :class:`PrefixCache`. Generation can look up a cached prefix,
  restore the returned state, and continue with only the uncached suffix.

They are not interchangeable attention kernels. A model's attention
computation still uses ordinary PyTorch math; changing cache management should
not require rewriting the model or generation loop.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

import torch


class KVCache(ABC):
    """Per-sequence full-attention KV storage."""

    @abstractmethod
    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``[batch, kv_heads, seq, head_dim]`` K/V and return all K/V."""

    @abstractmethod
    def reset(self) -> None:
        """Drop all cached layers."""

    @property
    @abstractmethod
    def seq_len(self) -> int:
        """Number of tokens currently cached (0 for an empty cache)."""


class ContiguousKVCache(KVCache):
    """Simple reference cache backing a model before PagedAttention is added."""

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

    def reset(self) -> None:
        self._layers.clear()

    @property
    def seq_len(self) -> int:
        if not self._layers:
            return 0
        return max(key.shape[2] for key, _ in self._layers.values())

    def clone(self) -> "ContiguousKVCache":
        clone = ContiguousKVCache()
        clone._layers = {
            layer_idx: (key.clone(), value.clone())
            for layer_idx, (key, value) in self._layers.items()
        }
        return clone


@dataclass(frozen=True)
class PrefixCacheMatch:
    """A cached token prefix and an opaque model state snapshot at its end."""

    matched_tokens: int
    state: Any


class PrefixCache(ABC):
    """Prefix-tree cache interface (future RadixAttention implementation)."""

    @abstractmethod
    def lookup(self, token_ids: Sequence[int]) -> PrefixCacheMatch | None:
        """Return the longest cached prefix state for ``token_ids``, if any."""

    @abstractmethod
    def insert(self, token_ids: Sequence[int], state: Any) -> None:
        """Store an opaque state snapshot associated with ``token_ids``."""

    @abstractmethod
    def clear(self) -> None:
        """Drop all cached prefixes."""
